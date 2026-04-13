#!/usr/bin/env python3
import torch
import torch.nn as nn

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

if __name__ == "__main__":
    # 创建模型实例
    model = TransformerModel(src_vocab_size=358, tgt_vocab_size=358)
    
    # 保存模型
    torch.save(model, 'checkpoints_bidirectional/best_model.pt')
    print("✅ 模型创建成功")