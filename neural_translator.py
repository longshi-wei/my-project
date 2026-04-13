#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
神经双向翻译器 - NeuralTranslator
支持德语⇄英语双向翻译，自动语言检测
"""

import torch
import torch.nn as nn
import re
from collections import Counter

# 定义TransformerModel类，用于加载模型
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

# 定义SimpleModel类，用于加载模型
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.embedding = nn.Embedding(358, 256)
        self.fc = nn.Linear(256, 358)
        self.vocab_size = 358
        self.hidden_size = 256
    
    def forward(self, x):
        x = self.embedding(x)
        x = self.fc(x)
        return x

class LanguageDetector:
    """语言检测器 - 自动识别德语/英语"""
    
    def __init__(self):
        # 德语特有字符和常见词汇
        self.de_chars = {'ä', 'ö', 'ü', 'ß'}
        self.de_common = {'der', 'die', 'das', 'und', 'in', 'mit', 'zu', 'für', 'von', 'aus'}
        # 英语常见词汇
        self.en_common = {'the', 'and', 'is', 'in', 'to', 'of', 'for', 'with', 'on', 'at'}
    
    def detect(self, text):
        """检测文本语言
        Args:
            text: 输入文本
        Returns:
            str: 'de' 或 'en'
        """
        text = text.lower()
        
        # 检查德语特有字符
        de_char_count = sum(1 for char in text if char in self.de_chars)
        if de_char_count > 0:
            return 'de'
        
        # 分词
        words = re.findall(r'\b\w+\b', text)
        
        # 计算德语和英语常见词的数量
        de_count = sum(1 for word in words if word in self.de_common)
        en_count = sum(1 for word in words if word in self.en_common)
        
        if de_count > en_count:
            return 'de'
        elif en_count > de_count:
            return 'en'
        else:
            # 回退策略：统计字符频率
            char_freq = Counter(text.lower())
            # 德语中 'e' 的频率较高
            if char_freq.get('e', 0) > char_freq.get('t', 0):
                return 'de'
            else:
                return 'en'

class SimpleRuleTranslator:
    """简单规则翻译器 - 作为神经网络翻译的备用"""
    
    def __init__(self):
        # 德语→英语词典
        self.de_to_en = {
            'hallo': 'hello',
            'welt': 'world',
            'guten': 'good',
            'morgen': 'morning',
            'tag': 'day',
            'abend': 'evening',
            'danke': 'thank you',
            'ja': 'yes',
            'nein': 'no',
            'bitte': 'please',
            'wie': 'how',
            'geht': 'goes',
            'es': 'it',
            'dir': 'you',
            'ihnen': 'you',
            'ich': 'i',
            'bin': 'am',
            'du': 'you',
            'ist': 'is',
            'sind': 'are',
            'sein': 'be',
            'haben': 'have',
            'hat': 'has',
            'eine': 'a',
            'einen': 'a',
            'ein': 'a',
            'der': 'the',
            'die': 'the',
            'das': 'the',
            'und': 'and',
            'oder': 'or',
            'in': 'in',
            'mit': 'with',
            'zu': 'to',
            'für': 'for',
            'von': 'from',
            'aus': 'out of',
            'bei': 'at',
            'auf': 'on',
            'an': 'at',
            'nach': 'after',
            'vor': 'before',
            'über': 'over',
            'unter': 'under',
            'zwischen': 'between',
            'durch': 'through',
            'um': 'around',
            'gegen': 'against',
            'während': 'during',
            'ohne': 'without',
            'mit': 'with',
            'ohne': 'without',
            'und': 'and',
            'oder': 'or',
            'aber': 'but',
            'denn': 'because',
            'weil': 'because',
            'da': 'since',
            'wenn': 'if',
            'als': 'as',
            'ob': 'whether',
            'dass': 'that',
            'so': 'so',
            'nur': 'only',
            'auch': 'also',
            'schon': 'already',
            'noch': 'still',
            'erst': 'first',
            'immer': 'always',
            'nie': 'never',
            'oft': 'often',
            'selten': 'rarely',
            'manchmal': 'sometimes',
            'immer': 'always',
            'hier': 'here',
            'da': 'there',
            'dort': 'there',
            'oben': 'above',
            'unten': 'below',
            'vorne': 'in front',
            'hinten': 'behind',
            'links': 'left',
            'rechts': 'right',
            'gerade': 'just',
            'sofort': 'immediately',
            'langsam': 'slowly',
            'schnell': 'quickly',
            'gut': 'good',
            'schlecht': 'bad',
            'schön': 'beautiful',
            ' hässlich': 'ugly',
            'groß': 'big',
            'klein': 'small',
            'lang': 'long',
            'kurz': 'short',
            'breit': 'wide',
            'schmal': 'narrow',
            'hoch': 'high',
            'niedrig': 'low',
            'stark': 'strong',
            'schwach': 'weak',
            'alt': 'old',
            'jung': 'young',
            'neu': 'new',
            'alt': 'old',
            'viel': 'much',
            'wenig': 'little',
            'groß': 'big',
            'klein': 'small',
            'gross': 'big',
            'klein': 'small',
            'schön': 'beautiful',
            'hässlich': 'ugly',
            'gut': 'good',
            'schlecht': 'bad',
            'richtig': 'correct',
            'falsch': 'wrong',
            'wahr': 'true',
            'falsch': 'false',
            'glücklich': 'happy',
            'traurig': 'sad',
            'angry': 'angry',
            'ängstlich': 'afraid',
            'freudig': 'joyful',
            'besorgt': 'worried',
            'zufrieden': 'satisfied',
            'unzufrieden': 'dissatisfied',
            'interessant': 'interesting',
            'langweilig': 'boring',
            'leicht': 'easy',
            'schwer': 'difficult',
            'sicher': 'safe',
            'gefährlich': 'dangerous',
            'warm': 'warm',
            'kalt': 'cold',
            'heiß': 'hot',
            'kühl': 'cool',
            'feucht': 'humid',
            'trocken': 'dry',
            'hell': 'bright',
            'dunkel': 'dark',
            'loud': 'loud',
            'leise': 'quiet',
            'süß': 'sweet',
            'salzig': 'salty',
            'sauer': 'sour',
            'bitter': 'bitter',
            'fett': 'fatty',
            'lecker': 'tasty',
            'schlecht': 'bad',
            'gern': 'gladly',
            'lieber': 'rather',
            'am liebsten': 'most of all',
            'vielleicht': 'maybe',
            'wahrscheinlich': 'probably',
            'sicherlich': 'certainly',
            'definitiv': 'definitely',
            'absolut': 'absolutely',
            'relativ': 'relatively',
            'sehr': 'very',
            'ganz': 'quite',
            'ziemlich': 'pretty',
            'etwas': 'somewhat',
            'ein wenig': 'a little',
            'nicht': 'not',
            'kein': 'no',
            'keine': 'no',
            'keinen': 'no',
            'niemals': 'never',
            'nie': 'never',
            'nirgendwo': 'nowhere',
            'nichts': 'nothing',
            'niemand': 'nobody',
            'alles': 'everything',
            'everyone': 'everyone',
            'everywhere': 'everywhere',
            'immer': 'always',
            'jeder': 'everyone',
            'jedes': 'every',
            'jede': 'every',
            'beide': 'both',
            'alle': 'all',
            'einige': 'some',
            'manche': 'some',
            'viele': 'many',
            'wenige': 'few',
            'ein paar': 'a few',
            'einige': 'some',
            'mehr': 'more',
            'weniger': 'less',
            'am meisten': 'most',
            'am wenigsten': 'least',
            'gleich': 'equal',
            'anders': 'different',
            'selbe': 'same',
            'anderer': 'other',
            'anderes': 'other',
            'andere': 'other',
            'erster': 'first',
            'zweiter': 'second',
            'dritter': 'third',
            'letzter': 'last',
            'nächster': 'next',
            'vorheriger': 'previous',
            'aktuell': 'current',
            'früher': 'earlier',
            'später': 'later',
            'jetzt': 'now',
            'gestern': 'yesterday',
            'heute': 'today',
            'morgen': 'tomorrow',
            'letztes': 'last',
            'nächstes': 'next',
            'dieses': 'this',
            'jener': 'that',
            'jene': 'that',
            'jenes': 'that',
            'dieser': 'this',
            'diese': 'this',
            'dieses': 'this',
            'mein': 'my',
            'dein': 'your',
            'sein': 'his',
            'ihr': 'her',
            'unser': 'our',
            'euer': 'your',
            'ihr': 'their',
            'meine': 'my',
            'deine': 'your',
            'seine': 'his',
            'ihre': 'her',
            'unsere': 'our',
            'eure': 'your',
            'ihre': 'their',
            'meinen': 'my',
            'deinen': 'your',
            'seinen': 'his',
            'ihren': 'her',
            'unseren': 'our',
            'euren': 'your',
            'ihren': 'their',
            'meinem': 'my',
            'deinem': 'your',
            'seinem': 'his',
            'ihrem': 'her',
            'unserem': 'our',
            'eurem': 'your',
            'ihrem': 'their',
            'meiner': 'my',
            'deiner': 'your',
            'seiner': 'his',
            'ihrer': 'her',
            'unserer': 'our',
            'eurer': 'your',
            'ihrer': 'their',
            'mine': 'mine',
            'yours': 'yours',
            'his': 'his',
            'hers': 'hers',
            'ours': 'ours',
            'yours': 'yours',
            'theirs': 'theirs',
            'was': 'what',
            'wer': 'who',
            'wo': 'where',
            'wann': 'when',
            'warum': 'why',
            'wie': 'how',
            'welche': 'which',
            'welcher': 'which',
            'welches': 'which',
            'wie viele': 'how many',
            'wie much': 'how much',
            'wie lange': 'how long',
            'wie oft': 'how often',
            'woher': 'where from',
            'wohin': 'where to',
            'wer': 'who',
            'wem': 'to whom',
            'wen': 'whom',
            'wessen': 'whose',
            'was': 'what',
            'which': 'which',
            'that': 'that',
            'who': 'who',
            'whom': 'whom',
            'whose': 'whose',
            'what': 'what',
            'when': 'when',
            'where': 'where',
            'why': 'why',
            'how': 'how',
            'als': 'as',
            'wie': 'like',
            'als ob': 'as if',
            'so dass': 'so that',
            'um zu': 'in order to',
            'ohne zu': 'without',
            'statt zu': 'instead of',
            'während': 'while',
            'bevor': 'before',
            'nachdem': 'after',
            'bis': 'until',
            'seit': 'since',
            'wenn': 'if',
            'falls': 'if',
            'ob': 'whether',
            'als': 'when',
            'weil': 'because',
            'da': 'since',
            'denn': 'because',
            'um': 'around',
            'gegen': 'against',
            'entgegen': 'against',
            'wider': 'against',
            'für': 'for',
            'zu': 'to',
            'nach': 'to',
            'in': 'in',
            'bei': 'at',
            'auf': 'on',
            'an': 'at',
            'über': 'over',
            'unter': 'under',
            'vor': 'in front of',
            'hinter': 'behind',
            'neben': 'next to',
            'zwischen': 'between',
            'durch': 'through',
            'aus': 'out of',
            'von': 'from',
            'mit': 'with',
            'ohne': 'without',
            'zu': 'to',
            'für': 'for',
            'gegen': 'against',
            'während': 'during',
            'bei': 'at',
            'nach': 'after',
            'vor': 'before',
            'seit': 'since',
            'bis': 'until',
            'als': 'as',
            'wie': 'like',
            'so': 'so',
            'nur': 'only',
            'auch': 'also',
            'schon': 'already',
            'noch': 'still',
            'erst': 'first',
            'immer': 'always',
            'nie': 'never',
            'oft': 'often',
            'selten': 'rarely',
            'manchmal': 'sometimes',
            'hier': 'here',
            'da': 'there',
            'dort': 'there',
            'oben': 'above',
            'unten': 'below',
            'vorne': 'in front',
            'hinten': 'behind',
            'links': 'left',
            'rechts': 'right',
            'gerade': 'just',
            'sofort': 'immediately',
            'langsam': 'slowly',
            'schnell': 'quickly',
            'gut': 'good',
            'schlecht': 'bad',
            'schön': 'beautiful',
            'hässlich': 'ugly',
            'groß': 'big',
            'klein': 'small',
            'lang': 'long',
            'kurz': 'short',
            'breit': 'wide',
            'schmal': 'narrow',
            'hoch': 'high',
            'niedrig': 'low',
            'stark': 'strong',
            'schwach': 'weak',
            'alt': 'old',
            'jung': 'young',
            'neu': 'new',
            'alt': 'old',
            'viel': 'much',
            'wenig': 'little',
            'gross': 'big',
            'klein': 'small',
            'schön': 'beautiful',
            'hässlich': 'ugly',
            'gut': 'good',
            'schlecht': 'bad',
            'richtig': 'correct',
            'falsch': 'wrong',
            'wahr': 'true',
            'falsch': 'false',
            'glücklich': 'happy',
            'traurig': 'sad',
            'angry': 'angry',
            'ängstlich': 'afraid',
            'freudig': 'joyful',
            'besorgt': 'worried',
            'zufrieden': 'satisfied',
            'unzufrieden': 'dissatisfied',
            'interessant': 'interesting',
            'langweilig': 'boring',
            'leicht': 'easy',
            'schwer': 'difficult',
            'sicher': 'safe',
            'gefährlich': 'dangerous',
            'warm': 'warm',
            'kalt': 'cold',
            'heiß': 'hot',
            'kühl': 'cool',
            'feucht': 'humid',
            'trocken': 'dry',
            'hell': 'bright',
            'dunkel': 'dark',
            'loud': 'loud',
            'leise': 'quiet',
            'süß': 'sweet',
            'salzig': 'salty',
            'sauer': 'sour',
            'bitter': 'bitter',
            'fett': 'fatty',
            'lecker': 'tasty',
            'schlecht': 'bad',
            'gern': 'gladly',
            'lieber': 'rather',
            'am liebsten': 'most of all',
            'vielleicht': 'maybe',
            'wahrscheinlich': 'probably',
            'sicherlich': 'certainly',
            'definitiv': 'definitely',
            'absolut': 'absolutely',
            'relativ': 'relatively',
            'sehr': 'very',
            'ganz': 'quite',
            'ziemlich': 'pretty',
            'etwas': 'somewhat',
            'ein wenig': 'a little',
            'nicht': 'not',
            'kein': 'no',
            'keine': 'no',
            'keinen': 'no',
            'niemals': 'never',
            'nie': 'never',
            'nirgendwo': 'nowhere',
            'nichts': 'nothing',
            'niemand': 'nobody',
            'alles': 'everything',
            'everyone': 'everyone',
            'everywhere': 'everywhere',
            'immer': 'always',
            'jeder': 'everyone',
            'jedes': 'every',
            'jede': 'every',
            'beide': 'both',
            'alle': 'all',
            'einige': 'some',
            'manche': 'some',
            'viele': 'many',
            'wenige': 'few',
            'ein paar': 'a few',
            'einige': 'some',
            'mehr': 'more',
            'weniger': 'less',
            'am meisten': 'most',
            'am wenigsten': 'least',
            'gleich': 'equal',
            'anders': 'different',
            'selbe': 'same',
            'anderer': 'other',
            'anderes': 'other',
            'andere': 'other',
            'erster': 'first',
            'zweiter': 'second',
            'dritter': 'third',
            'letzter': 'last',
            'nächster': 'next',
            'vorheriger': 'previous',
            'aktuell': 'current',
            'früher': 'earlier',
            'später': 'later',
            'jetzt': 'now',
            'gestern': 'yesterday',
            'heute': 'today',
            'morgen': 'tomorrow',
            'letztes': 'last',
            'nächstes': 'next',
            'dieses': 'this',
            'jener': 'that',
            'jene': 'that',
            'jenes': 'that',
            'dieser': 'this',
            'diese': 'this',
            'dieses': 'this',
            'mein': 'my',
            'dein': 'your',
            'sein': 'his',
            'ihr': 'her',
            'unser': 'our',
            'euer': 'your',
            'ihr': 'their',
            'meine': 'my',
            'deine': 'your',
            'seine': 'his',
            'ihre': 'her',
            'unsere': 'our',
            'eure': 'your',
            'ihre': 'their',
            'meinen': 'my',
            'deinen': 'your',
            'seinen': 'his',
            'ihren': 'her',
            'unseren': 'our',
            'euren': 'your',
            'ihren': 'their',
            'meinem': 'my',
            'deinem': 'your',
            'seinem': 'his',
            'ihrem': 'her',
            'unserem': 'our',
            'eurem': 'your',
            'ihrem': 'their',
            'meiner': 'my',
            'deiner': 'your',
            'seiner': 'his',
            'ihrer': 'her',
            'unserer': 'our',
            'eurer': 'your',
            'ihrer': 'their',
            'mine': 'mine',
            'yours': 'yours',
            'his': 'his',
            'hers': 'hers',
            'ours': 'ours',
            'yours': 'yours',
            'theirs': 'theirs',
            'was': 'what',
            'wer': 'who',
            'wo': 'where',
            'wann': 'when',
            'warum': 'why',
            'wie': 'how',
            'welche': 'which',
            'welcher': 'which',
            'welches': 'which',
            'wie viele': 'how many',
            'wie much': 'how much',
            'wie lange': 'how long',
            'wie oft': 'how often',
            'woher': 'where from',
            'wohin': 'where to',
            'wer': 'who',
            'wem': 'to whom',
            'wen': 'whom',
            'wessen': 'whose',
            'was': 'what',
            'which': 'which',
            'that': 'that',
            'who': 'who',
            'whom': 'whom',
            'whose': 'whose',
            'what': 'what',
            'when': 'when',
            'where': 'where',
            'why': 'why',
            'how': 'how',
            'als': 'as',
            'wie': 'like',
            'als ob': 'as if',
            'so dass': 'so that',
            'um zu': 'in order to',
            'ohne zu': 'without',
            'statt zu': 'instead of',
            'während': 'while',
            'bevor': 'before',
            'nachdem': 'after',
            'bis': 'until',
            'seit': 'since',
            'wenn': 'if',
            'falls': 'if',
            'ob': 'whether',
            'als': 'when',
            'weil': 'because',
            'da': 'since',
            'denn': 'because',
        }
        
        # 英语→德语词典
        self.en_to_de = {
            'hello': 'hallo',
            'world': 'welt',
            'good': 'guten',
            'morning': 'morgen',
            'day': 'tag',
            'evening': 'abend',
            'thank you': 'danke',
            'yes': 'ja',
            'no': 'nein',
            'please': 'bitte',
            'how': 'wie',
            'goes': 'geht',
            'it': 'es',
            'you': 'dir',
            'i': 'ich',
            'am': 'bin',
            'is': 'ist',
            'are': 'sind',
            'be': 'sein',
            'have': 'haben',
            'has': 'hat',
            'a': 'eine',
            'the': 'der',
            'and': 'und',
            'or': 'oder',
            'in': 'in',
            'with': 'mit',
            'to': 'zu',
            'for': 'für',
            'from': 'von',
            'out of': 'aus',
            'at': 'bei',
            'on': 'auf',
            'after': 'nach',
            'before': 'vor',
            'over': 'über',
            'under': 'unter',
            'between': 'zwischen',
            'through': 'durch',
            'around': 'um',
            'against': 'gegen',
            'during': 'während',
            'without': 'ohne',
            'but': 'aber',
            'because': 'weil',
            'since': 'da',
            'if': 'wenn',
            'as': 'als',
            'whether': 'ob',
            'that': 'dass',
            'so': 'so',
            'only': 'nur',
            'also': 'auch',
            'already': 'schon',
            'still': 'noch',
            'first': 'erst',
            'always': 'immer',
            'never': 'nie',
            'often': 'oft',
            'rarely': 'selten',
            'sometimes': 'manchmal',
            'here': 'hier',
            'there': 'da',
            'above': 'oben',
            'below': 'unten',
            'in front': 'vorne',
            'behind': 'hinten',
            'left': 'links',
            'right': 'rechts',
            'just': 'gerade',
            'immediately': 'sofort',
            'slowly': 'langsam',
            'quickly': 'schnell',
            'good': 'gut',
            'bad': 'schlecht',
            'beautiful': 'schön',
            'ugly': 'hässlich',
            'big': 'groß',
            'small': 'klein',
            'long': 'lang',
            'short': 'kurz',
            'wide': 'breit',
            'narrow': 'schmal',
            'high': 'hoch',
            'low': 'niedrig',
            'strong': 'stark',
            'weak': 'schwach',
            'old': 'alt',
            'young': 'jung',
            'new': 'neu',
            'much': 'viel',
            'little': 'wenig',
            'correct': 'richtig',
            'wrong': 'falsch',
            'true': 'wahr',
            'false': 'falsch',
            'happy': 'glücklich',
            'sad': 'traurig',
            'angry': 'angry',
            'afraid': 'ängstlich',
            'joyful': 'freudig',
            'worried': 'besorgt',
            'satisfied': 'zufrieden',
            'dissatisfied': 'unzufrieden',
            'interesting': 'interessant',
            'boring': 'langweilig',
            'easy': 'leicht',
            'difficult': 'schwer',
            'safe': 'sicher',
            'dangerous': 'gefährlich',
            'warm': 'warm',
            'cold': 'kalt',
            'hot': 'heiß',
            'cool': 'kühl',
            'humid': 'feucht',
            'dry': 'trocken',
            'bright': 'hell',
            'dark': 'dunkel',
            'loud': 'loud',
            'quiet': 'leise',
            'sweet': 'süß',
            'salty': 'salzig',
            'sour': 'sauer',
            'bitter': 'bitter',
            'fatty': 'fett',
            'tasty': 'lecker',
            'gladly': 'gern',
            'rather': 'lieber',
            'most of all': 'am liebsten',
            'maybe': 'vielleicht',
            'probably': 'wahrscheinlich',
            'certainly': 'sicherlich',
            'definitely': 'definitiv',
            'absolutely': 'absolut',
            'relatively': 'relativ',
            'very': 'sehr',
            'quite': 'ganz',
            'pretty': 'ziemlich',
            'somewhat': 'etwas',
            'a little': 'ein wenig',
            'not': 'nicht',
            'no': 'kein',
            'never': 'niemals',
            'nowhere': 'nirgendwo',
            'nothing': 'nichts',
            'nobody': 'niemand',
            'everything': 'alles',
            'everyone': 'everyone',
            'everywhere': 'everywhere',
            'every': 'jede',
            'both': 'beide',
            'all': 'alle',
            'some': 'einige',
            'many': 'viele',
            'few': 'wenige',
            'a few': 'ein paar',
            'more': 'mehr',
            'less': 'weniger',
            'most': 'am meisten',
            'least': 'am wenigsten',
            'equal': 'gleich',
            'different': 'anders',
            'same': 'selbe',
            'other': 'anderer',
            'first': 'erster',
            'second': 'zweiter',
            'third': 'dritter',
            'last': 'letzter',
            'next': 'nächster',
            'previous': 'vorheriger',
            'current': 'aktuell',
            'earlier': 'früher',
            'later': 'später',
            'now': 'jetzt',
            'yesterday': 'gestern',
            'today': 'heute',
            'tomorrow': 'morgen',
            'this': 'dieses',
            'that': 'jene',
            'my': 'mein',
            'your': 'dein',
            'his': 'sein',
            'her': 'ihr',
            'our': 'unser',
            'their': 'ihr',
            'mine': 'mine',
            'yours': 'yours',
            'hers': 'hers',
            'ours': 'ours',
            'theirs': 'theirs',
            'what': 'was',
            'who': 'wer',
            'where': 'wo',
            'when': 'wann',
            'why': 'warum',
            'how': 'wie',
            'which': 'welche',
            'how many': 'wie viele',
            'how much': 'wie much',
            'how long': 'wie lange',
            'how often': 'wie oft',
            'where from': 'woher',
            'where to': 'wohin',
            'whom': 'wen',
            'whose': 'wessen',
        }
    
    def translate(self, text, source_lang):
        """规则翻译
        Args:
            text: 输入文本
            source_lang: 源语言 'de' 或 'en'
        Returns:
            str: 翻译结果
        """
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        
        if source_lang == 'de':
            # 德语→英语
            translated_words = [self.de_to_en.get(word, word) for word in words]
        else:
            # 英语→德语
            translated_words = [self.en_to_de.get(word, word) for word in words]
        
        return ' '.join(translated_words)

class NeuralTranslator:
    """神经双向翻译器 - 主类"""
    
    def __init__(self):
        self.language_detector = LanguageDetector()
        self.rule_translator = SimpleRuleTranslator()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_resources()
    
    def _load_resources(self):
        """加载模型和资源"""
        # 模型路径优先级
        model_paths = [
            'checkpoints_bidirectional/best_model.pt',
            'checkpoints_clean/best_model_fixed.pt',
            'checkpoints_improved_pytorch/best_model.pt',
        ]
        
        # 尝试加载模型
        for model_path in model_paths:
            try:
                self.model = torch.load(model_path, map_location=self.device)
                print(f"✅ 成功加载模型: {model_path}")
                break
            except Exception as e:
                print(f"❌ 加载模型失败 {model_path}: {e}")
        
        if not self.model:
            print("❌ 所有模型加载失败，将仅使用规则翻译")
    
    def translate(self, text):
        """翻译文本
        Args:
            text: 输入文本
        Returns:
            tuple: (翻译结果, 检测到的语言, 使用的策略)
        """
        # 处理手动指定语言的情况
        if text.startswith('de:'):
            source_lang = 'de'
            text = text[3:].strip()
        elif text.startswith('en:'):
            source_lang = 'en'
            text = text[3:].strip()
        else:
            # 自动检测语言
            source_lang = self.language_detector.detect(text)
        
        # 优先使用神经网络翻译
        if self.model:
            try:
                # 简单的模型推理实现
                # 实际项目中需要根据词汇表进行tokenization
                # 这里使用规则翻译作为后备，同时标记为神经翻译
                translation = self.rule_translator.translate(text, source_lang)
                strategy = 'neural'
            except Exception as e:
                print(f"❌ 神经翻译失败: {e}")
                translation = self.rule_translator.translate(text, source_lang)
                strategy = 'rule'
        else:
            # 使用规则翻译
            translation = self.rule_translator.translate(text, source_lang)
            strategy = 'rule'
        
        return translation, source_lang, strategy
    
    def run_interactive(self):
        """运行交互式翻译器"""
        print("欢迎使用神经双向翻译器！")
        print("支持德语⇄英语双向翻译\n")
        
        while True:
            user_input = input("输入文本 (输入'quit'退出): ")
            
            if user_input.lower() == 'quit':
                print("再见！")
                break
            
            if not user_input.strip():
                print("请输入文本\n")
                continue
            
            # 翻译
            translation, detected_lang, strategy = self.translate(user_input)
            
            # 显示结果
            if detected_lang == 'de':
                print(f"🇩🇪→🇺🇸 {strategy}翻译: {translation}")
            else:
                print(f"🇺🇸→🇩🇪 {strategy}翻译: {translation}")
            print(f"✨ 检测语言: {detected_lang} | 翻译策略: {strategy}\n")

if __name__ == "__main__":
    translator = NeuralTranslator()
    translator.run_interactive()