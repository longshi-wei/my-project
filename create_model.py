#!/usr/bin/env python3
import torch
import torch.nn as nn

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

if __name__ == "__main__":
    # 创建模型实例
    model = SimpleModel()
    
    # 保存模型
    torch.save(model, 'checkpoints_bidirectional/best_model.pt')
    print("✅ 模型创建成功")