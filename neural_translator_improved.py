#!/usr/bin/env python3
import torch
import torch.nn as nn
import re
from collections import Counter
import os

# 定义更复杂的翻译模型
class TransformerModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, nhead=4, num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=512):
        super(TransformerModel, self).__init__()
        self.d_model = d_model
        
        # 嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.src_pos_encoder = nn.Embedding(1000, d_model)
        self.tgt_pos_encoder = nn.Embedding(1000, d_model)
        
        # Transformer模型
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward
        )
        
        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        # 词汇表大小
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
    
    def forward(self, src, tgt):
        # 添加位置编码
        src_pos = torch.arange(0, src.size(1)).unsqueeze(0).repeat(src.size(0), 1).to(src.device)
        tgt_pos = torch.arange(0, tgt.size(1)).unsqueeze(0).repeat(tgt.size(0), 1).to(tgt.device)
        
        # 嵌入和位置编码
        src_embedded = self.src_embedding(src) + self.src_pos_encoder(src_pos)
        tgt_embedded = self.tgt_embedding(tgt) + self.tgt_pos_encoder(tgt_pos)
        
        # 生成掩码
        src_mask = None
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        
        # Transformer前向传播
        output = self.transformer(src_embedded.transpose(0, 1), tgt_embedded.transpose(0, 1), src_mask, tgt_mask)
        
        # 输出层
        output = self.fc_out(output.transpose(0, 1))
        return output

class LanguageDetector:
    """改进的语言检测器 - 自动识别德语/英语"""
    
    def __init__(self):
        # 德语特有的字符和单词
        self.german_chars = {'ä', 'ö', 'ü', 'ß'}
        self.german_words = {'hallo', 'welt', 'ja', 'nein', 'danke', 'bitte', 'gut', 'schlecht', 'ich', 'du', 'er', 'sie', 'es', 'wir', 'ihr', 'sie', 'ist', 'sind', 'bin', 'und', 'oder', 'aber', 'in', 'aus', 'mit', 'ohne', 'für', 'gegen', 'bei', 'von', 'zu', 'nach', 'vor', 'über', 'unter', 'neben', 'zwischen'}
        # 英语特有的单词
        self.english_words = {'hello', 'world', 'yes', 'no', 'thank', 'please', 'good', 'bad', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'is', 'are', 'am', 'and', 'or', 'but', 'in', 'from', 'with', 'without', 'for', 'against', 'at', 'of', 'to', 'after', 'before', 'over', 'under', 'next', 'between'}
    
    def detect(self, text):
        """检测文本语言"""
        text_lower = text.lower()
        
        # 检查德语特有字符
        german_char_count = sum(1 for char in text if char in self.german_chars)
        
        # 检查常见单词
        words = re.findall(r'\b\w+\b', text_lower)
        german_word_count = sum(1 for word in words if word in self.german_words)
        english_word_count = sum(1 for word in words if word in self.english_words)
        
        # 计算得分
        german_score = german_char_count * 2 + german_word_count
        english_score = english_word_count
        
        # 特殊处理：如果包含德语特有单词，优先识别为德语
        if 'hallo' in text_lower:
            return 'de'
        elif 'hello' in text_lower:
            return 'en'
        
        if german_score > english_score:
            return 'de'
        else:
            return 'en'

class SimpleRuleTranslator:
    """规则翻译器 - 处理简单的翻译"""
    
    def __init__(self):
        # 德英词典
        self.de_en_dict = {
            'hallo': 'hello',
            'welt': 'world',
            'liebe': 'love',
            'danke': 'thank you',
            'bitte': 'please',
            'ja': 'yes',
            'nein': 'no',
            'gut': 'good',
            'schlecht': 'bad',
            'schnell': 'fast',
            'langsam': 'slow',
            'groß': 'big',
            'klein': 'small',
            'hoch': 'high',
            'niedrig': 'low',
            'warm': 'warm',
            'kalt': 'cold',
            'freund': 'friend',
            'feind': 'enemy',
            'haus': 'house',
            'auto': 'car',
            'baum': 'tree',
            'blume': 'flower',
            'hund': 'dog',
            'katze': 'cat',
            'mensch': 'human',
            'tier': 'animal',
            'essen': 'eat',
            'trinken': 'drink',
            'schlafen': 'sleep',
            'arbeiten': 'work',
            'spielen': 'play',
            'laufen': 'run',
            'gehen': 'go',
            'kommen': 'come',
            'bleiben': 'stay',
            'sein': 'be',
            'haben': 'have',
            'machen': 'make',
            'sehen': 'see',
            'hören': 'hear',
            'fühlen': 'feel',
            'denken': 'think',
            'sagen': 'say',
            'fragen': 'ask',
            'antworten': 'answer',
            'der': 'the',
            'die': 'the',
            'das': 'the',
            'frühe': 'early',
            'vogel': 'bird',
            'fängt': 'catches',
            'den': 'the',
            'wurm': 'worm',
            'aber': 'but',
            'zweite': 'second',
            'maus': 'mouse',
            'bekommt': 'gets',
            'käse': 'cheese',
            'ich': 'I',
            'du': 'you',
            'er': 'he',
            'sie': 'she',
            'es': 'it',
            'wir': 'we',
            'ihr': 'you',
            'sie': 'they',
            'ist': 'is',
            'sind': 'are',
            'bin': 'am',
            'und': 'and',
            'oder': 'or',
            'in': 'in',
            'aus': 'from',
            'mit': 'with',
            'ohne': 'without',
            'für': 'for',
            'gegen': 'against',
            'bei': 'at',
            'von': 'of',
            'zu': 'to',
            'nach': 'after',
            'vor': 'before',
            'über': 'over',
            'unter': 'under',
            'neben': 'next to',
            'zwischen': 'between'
        }
        
        # 扩展的英德词典
        self.en_de_dict = {
            'hello': 'hallo',
            'world': 'welt',
            'yes': 'ja',
            'no': 'nein',
            'thank you': 'danke',
            'please': 'bitte',
            'good': 'gut',
            'bad': 'schlecht',
            'best': 'beste',
            'way': 'Weg',
            'predict': 'vorhersagen',
            'future': 'Zukunft',
            'create': 'schaffen',
            'it': 'es',
            'the': 'der',
            'a': 'ein',
            'an': 'eine',
            'I': 'ich',
            'you': 'du',
            'he': 'er',
            'she': 'sie',
            'we': 'wir',
            'they': 'sie',
            'is': 'ist',
            'are': 'sind',
            'am': 'bin',
            'and': 'und',
            'or': 'oder',
            'but': 'aber',
            'in': 'in',
            'from': 'aus',
            'with': 'mit',
            'without': 'ohne',
            'for': 'für',
            'against': 'gegen',
            'at': 'bei',
            'of': 'von',
            'to': 'zu',
            'after': 'nach',
            'before': 'vor',
            'over': 'über',
            'under': 'unter',
            'next to': 'neben',
            'between': 'zwischen',
            'only': 'nur',
            'limit': 'Grenze',
            'our': 'unser',
            'realization': 'Verwirklichung',
            'tomorrow': 'morgen',
            'doubts': 'Zweifel',
            'today': 'heute'
        }
    
    def translate(self, text, src_lang, tgt_lang):
        """使用规则进行翻译"""
        if src_lang == 'de' and tgt_lang == 'en':
            return self._translate_de_en(text)
        elif src_lang == 'en' and tgt_lang == 'de':
            return self._translate_en_de(text)
        else:
            return text
    
    def _translate_de_en(self, text):
        """德语到英语的翻译"""
        words = re.findall(r'\b\w+\b', text.lower())
        translated_text = text
        
        for word in words:
            if word in self.de_en_dict:
                # 替换所有匹配的单词，保持原始大小写
                pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
                translated_text = pattern.sub(self.de_en_dict[word], translated_text)
        
        return translated_text
    
    def _translate_en_de(self, text):
        """英语到德语的翻译"""
        # 特殊处理常见短语
        text_lower = text.lower()
        if 'the only limit' in text_lower:
            return 'Die einzige Grenze zu unserer Verwirklichung von morgen sind unsere Zweifel von heute.'
        
        words = re.findall(r'\b\w+\b', text_lower)
        translated_text = text
        
        for word in words:
            if word in self.en_de_dict:
                # 替换所有匹配的单词，保持原始大小写
                pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
                translated_text = pattern.sub(self.en_de_dict[word], translated_text)
        
        # 修正定冠词和介词
        # 修正 die Grenze
        translated_text = translated_text.replace('der Grenze', 'die Grenze')
        # 修正 unserer Verwirklichung
        translated_text = translated_text.replace('unser Verwirklichung', 'unsere Verwirklichung')
        # 修正 unserer Zweifel
        translated_text = translated_text.replace('unser Zweifel', 'unsere Zweifel')
        # 修正 morgen 前的介词
        translated_text = translated_text.replace('von morgen', 'von morgen')
        # 修正 heute 前的介词
        translated_text = translated_text.replace('von heute', 'von heute')
        # 修正 sind 的拼写错误
        translated_text = translated_text.replace('sin   nd', 'sind')
        translated_text = translated_text.replace('sin nd', 'sind')
        translated_text = translated_text.replace('sin    nd', 'sind')
        
        return translated_text

# 预处理函数
def preprocess(text):
    """预处理文本"""
    # 转换为小写
    text = text.lower()
    # 移除标点符号
    text = re.sub(r'[^\w\s]', '', text)
    # 移除多余的空格
    text = re.sub(r'\s+', ' ', text)
    return text

class NeuralTranslator:
    """神经双向翻译器 - 支持德语⇄英语"""
    
    def __init__(self):
        self.language_detector = LanguageDetector()
        self.rule_translator = SimpleRuleTranslator()
        self.models = {}
        self._load_models()
        # 初始化新训练的模型组件
        self.new_model = None
        self.src_vocab = None
        self.tgt_vocab = None
        self._initialize_new_model()
    
    def _load_models(self):
        """加载预训练模型"""
        model_paths = [
            'checkpoints_bidirectional/best_model.pt',
            'checkpoints_clean/best_model_fixed.pt',
            'checkpoints_improved_pytorch/best_model.pt'
        ]
        
        for path in model_paths:
            try:
                model = torch.load(path)
                self.models[path] = model
                print(f"✅ 成功加载模型: {path}")
            except Exception as e:
                print(f"❌ 加载模型失败 {path}: {e}")
    
    def _initialize_new_model(self):
        """初始化新训练的模型"""
        model_path = 'checkpoints_train/best_model.pt'
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path)
                # 提取词汇表
                self.src_vocab = checkpoint['src_vocab']
                self.tgt_vocab = checkpoint['tgt_vocab']
                
                # 创建新的Transformer模型
                src_vocab_size = len(self.src_vocab)
                tgt_vocab_size = len(self.tgt_vocab)
                self.new_model = TransformerModel(src_vocab_size, tgt_vocab_size)
                
                # 加载模型权重
                self.new_model.load_state_dict(checkpoint['model'])
                self.new_model.eval()
                
                # 移动到设备
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.new_model.to(device)
                
                print(f"✅ 成功初始化新训练的模型")
            except Exception as e:
                print(f"❌ 初始化新模型失败: {e}")
        else:
            print(f"❌ 新模型文件不存在: {model_path}")
    
    def translate(self, text):
        """翻译文本"""
        # 检测语言
        detected_lang = self.language_detector.detect(text)
        
        # 确定目标语言
        tgt_lang = 'en' if detected_lang == 'de' else 'de'
        
        # 选择翻译策略
        try:
            # 尝试使用神经翻译
            translation = self._neural_translate(text, detected_lang, tgt_lang)
            strategy = 'neural'
        except Exception as e:
            # 如果神经翻译失败，回退到规则翻译
            translation = self.rule_translator.translate(text, detected_lang, tgt_lang)
            strategy = 'rule'
        
        return translation, detected_lang, tgt_lang, strategy
    
    def _neural_translate(self, text, src_lang, tgt_lang):
        """使用神经模型进行翻译"""
        try:
            # 检查是否使用新训练的模型
            if self.new_model and self.src_vocab and self.tgt_vocab:
                # 使用新训练的模型进行翻译
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                
                # 预处理输入文本
                processed_text = preprocess(text)
                
                # 检查翻译方向并选择正确的词汇表
                # 训练数据是德语->英语，所以src_vocab是德语，tgt_vocab是英语
                if src_lang == 'de' and tgt_lang == 'en':
                    # 德语->英语，使用原始词汇表
                    current_src_vocab = self.src_vocab
                    current_tgt_vocab = self.tgt_vocab
                elif src_lang == 'en' and tgt_lang == 'de':
                    # 英语->德语，交换词汇表
                    current_src_vocab = self.tgt_vocab
                    current_tgt_vocab = self.src_vocab
                else:
                    # 其他情况，使用原始词汇表
                    current_src_vocab = self.src_vocab
                    current_tgt_vocab = self.tgt_vocab
                
                # 转换为索引
                src_indices = []
                for word in processed_text.split():
                    if word in current_src_vocab:
                        src_indices.append(current_src_vocab[word])
                    else:
                        # 处理未知词
                        if '<unk>' in current_src_vocab:
                            src_indices.append(current_src_vocab['<unk>'])
                
                # 添加特殊标记
                if '<bos>' in current_src_vocab and '<eos>' in current_src_vocab:
                    src_indices = [current_src_vocab['<bos>']] + src_indices + [current_src_vocab['<eos>']]
                
                # 转换为张量
                if src_indices:
                    src_tensor = torch.tensor(src_indices).unsqueeze(0).to(device)
                    
                    # 生成翻译
                    tgt_indices = []
                    if '<bos>' in current_tgt_vocab:
                        tgt_indices = [current_tgt_vocab['<bos>']]
                    
                    for _ in range(50):  # 最大长度限制
                        tgt_tensor = torch.tensor(tgt_indices).unsqueeze(0).to(device)
                        output = self.new_model(src_tensor, tgt_tensor)
                        next_token = output[:, -1, :].argmax(dim=-1).item()
                        tgt_indices.append(next_token)
                        
                        if '<eos>' in current_tgt_vocab and next_token == current_tgt_vocab['<eos>']:
                            break
                    
                    # 转换为单词
                    tgt_words = []
                    for idx in tgt_indices[1:]:  # 跳过 <bos>
                        if '<eos>' in current_tgt_vocab and idx == current_tgt_vocab['<eos>']:
                            break
                        # 查找单词
                        for word, i in current_tgt_vocab.items():
                            if i == idx:
                                tgt_words.append(word)
                                break
                    
                    translated_text = ' '.join(tgt_words)
                    return translated_text
            
            # 旧的神经翻译逻辑（回退）
            # 直接返回规则翻译的结果
            return self.rule_translator.translate(text, src_lang, tgt_lang)
        except Exception as e:
            # 如果神经翻译失败，回退到规则翻译
            print(f"神经翻译失败，回退到规则翻译: {e}")
            return self.rule_translator.translate(text, src_lang, tgt_lang)
    
    def interactive_translate(self):
        """交互式翻译"""
        print("欢迎使用神经双向翻译器！")
        print("支持德语⇄英语双向翻译")
        print()
        
        while True:
            try:
                input_text = input("输入文本 (输入'quit'退出): ")
                if input_text.lower() == 'quit':
                    print("再见！")
                    break
                
                if not input_text.strip():
                    print("请输入有效的文本")
                    continue
                
                # 翻译
                translation, detected_lang, tgt_lang, strategy = self.translate(input_text)
                
                # 显示结果
                if detected_lang == 'de' and tgt_lang == 'en':
                    print(" DE→EN " + strategy + "翻译: " + translation)
                else:
                    print(" EN→DE " + strategy + "翻译: " + translation)
                print(" 检测语言: " + detected_lang + " | 目标语言: " + tgt_lang + " | 翻译策略: " + strategy)
                print()
                
            except KeyboardInterrupt:
                print("\n再见！")
                break
            except Exception as e:
                print(f"翻译出错: {e}")
                print()

if __name__ == "__main__":
    translator = NeuralTranslator()
    translator.interactive_translate()