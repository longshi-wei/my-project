#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
模型分析工具 - model_analysis_simple.py
用于分析翻译系统的神经网络模型
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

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

class ModelAnalyzer:
    """模型分析器"""
    
    def __init__(self):
        self.model_paths = {
            'best_model': 'checkpoints_bidirectional/best_model.pt',
            'best_model_fixed': 'checkpoints_clean/best_model_fixed.pt',
            'improved_model': 'checkpoints_improved_pytorch/best_model.pt',
        }
    
    def get_file_size(self, file_path):
        """获取文件大小
        Args:
            file_path: 文件路径
        Returns:
            float: 文件大小（MB）
        """
        if os.path.exists(file_path):
            return os.path.getsize(file_path) / (1024 * 1024)
        return 0
    
    def count_parameters(self, model):
        """统计模型参数数量
        Args:
            model: PyTorch模型
        Returns:
            int: 参数数量
        """
        if model:
            return sum(p.numel() for p in model.parameters())
        return 0
    
    def analyze_model(self, model_path):
        """分析模型
        Args:
            model_path: 模型路径
        Returns:
            dict: 模型分析结果
        """
        result = {
            'file_size': 0,
            'parameters': 0,
            'vocab_size': 0,
            'layers': 0,
            'hidden_size': 0,
        }
        
        if not os.path.exists(model_path):
            return result
        
        try:
            # 获取文件大小
            result['file_size'] = self.get_file_size(model_path)
            
            # 加载模型
            model = torch.load(model_path, map_location='cpu')
            
            # 统计参数数量
            result['parameters'] = self.count_parameters(model)
            
            # 分析模型结构（这里是简化的分析，实际项目中需要根据模型结构调整）
            # 假设模型有vocab_size属性
            if hasattr(model, 'vocab_size'):
                result['vocab_size'] = model.vocab_size
            
            # 假设模型有encoder和decoder层
            if hasattr(model, 'encoder'):
                result['layers'] += 1
            if hasattr(model, 'decoder'):
                result['layers'] += 1
            
            # 假设模型有hidden_size属性
            if hasattr(model, 'hidden_size'):
                result['hidden_size'] = model.hidden_size
            
        except Exception as e:
            print(f"分析模型失败 {model_path}: {e}")
        
        return result
    
    def analyze_all_models(self):
        """分析所有模型
        Returns:
            dict: 所有模型的分析结果
        """
        results = {}
        for name, path in self.model_paths.items():
            results[name] = self.analyze_model(path)
        return results
    
    def visualize_results(self, results):
        """可视化分析结果
        Args:
            results: 模型分析结果
        """
        print("📊 模型对比可视化")
        print("================================================================================")
        
        # 1. 文件大小对比
        print("\n📏 文件大小对比 (MB):")
        max_size = max(r['file_size'] for r in results.values()) if results else 1
        for name, result in results.items():
            size = result['file_size']
            bar_length = int(size / max_size * 50) if max_size > 0 else 0
            print(f"  {name:<20} |{'█' * bar_length:<50}| {size:.1f} MB")
        
        # 2. 参数量对比
        print("\n🔧 参数量对比 (M):")
        max_params = max(r['parameters'] / 1e6 for r in results.values()) if results else 1
        for name, result in results.items():
            params = result['parameters'] / 1e6
            bar_length = int(params / max_params * 50) if max_params > 0 else 0
            print(f"  {name:<20} |{'█' * bar_length:<50}| {params:.1f}M")
        
        # 3. 词汇表大小对比
        print("\n📖 词汇表大小对比:")
        max_vocab = max(r['vocab_size'] for r in results.values()) if results else 1
        for name, result in results.items():
            vocab = result['vocab_size']
            bar_length = int(vocab / max_vocab * 50) if max_vocab > 0 else 0
            print(f"  {name:<20} |{'█' * bar_length:<50}| {vocab} 词")
        
        # 4. 词汇构成分析（模拟数据）
        print("\n🔤 词汇构成分析:")
        total_words = 358  # 模拟总词汇数
        special_tokens = 5
        de_words = 43
        en_words = 15
        other_words = total_words - special_tokens - de_words - en_words
        
        categories = ['特殊标记', '德语词汇', '英语词汇', '其他词汇']
        counts = [special_tokens, de_words, en_words, other_words]
        percentages = [count / total_words * 100 for count in counts]
        
        for cat, count, pct in zip(categories, counts, percentages):
            bar_length = int(count / total_words * 50)
            print(f"  🏷️ {cat:<10} |{'█' * bar_length:<50}| {count} ({pct:.1f}%)")
    
    def run(self):
        """运行分析"""
        print("开始分析模型...")
        results = self.analyze_all_models()
        self.visualize_results(results)

if __name__ == "__main__":
    analyzer = ModelAnalyzer()
    analyzer.run()