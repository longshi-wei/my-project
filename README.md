# SemLing-MNMT 实用项目运行说明书

## 📋 项目简介

**SemLing-MNMT** 是一个实用的德语-英语双向神经机器翻译系统。本项目提供了完整的翻译解决方案，包含训练好的模型、智能语言检测、多策略翻译和详细的模型分析工具。

### 🎯 项目亮点
- ✅ **开箱即用**: 无需复杂配置，直接运行
- 🔄 **双向翻译**: 德语⇄英语自动检测翻译
- 🧠 **智能检测**: 自动识别输入语言
- 🛡️ **多策略备用**: 神经网络+规则翻译保证可用性
- 📊 **完整分析**: 模型性能和结构分析工具

---

## 🚀 快速开始

### 系统要求
- **Python**: 3.7+ 
- **内存**: 至少 4GB RAM
- **存储**: 至少 2GB 可用空间
- **GPU**: 可选（CPU也可运行）

### 1分钟快速体验

```bash
# 1. 克隆项目
git clone <your-project-url>
cd SemLing-MNMT-main

# 2. 安装依赖
pip install torch torchvision

# 3. 直接运行翻译器
python neural_translator.py
```

就这么简单！翻译器将自动加载最佳可用模型。

---

## 🔧 核心功能

### 1. 智能双向翻译器 (`neural_translator.py`)

这是项目的核心组件，提供完整的翻译解决方案：

#### 功能特性
- **自动语言检测**: 无需指定源语言
- **神经网络翻译**: 使用训练好的Transformer模型
- **规则翻译备用**: 当神经网络不可用时的可靠备选
- **交互式界面**: 友好的命令行交互
- **批量翻译**: 支持多句翻译

#### 使用方法

```bash
# 启动交互式翻译器
python neural_translator.py

# 在交互界面中输入文本即可翻译
> 输入文本: Guten Morgen
🇩🇪→🇺🇸 神经翻译: Good morning
✨ 检测语言: de | 翻译策略: neural
```

#### 支持的输入格式
```bash
# 自动检测语言
Hallo Welt                    # 自动识别为德语

# 手动指定语言  
de: Guten Tag                 # 明确指定德语
en: Good morning              # 明确指定英语

# 批量输入
Hallo. Wie geht es dir?       # 多句翻译
```

### 2. 模型分析工具 (`model_analysis_simple.py`)

深入了解翻译系统的神经网络模型：

```bash
# 运行模型分析
python model_analysis_simple.py

# 输出示例：
📊 模型对比可视化
================================================================================
📏 文件大小对比 (MB):
  best_model           |██████████████████████████████████████████████████| 519.3 MB
  best_model_fixed     |████████████████████████████                       | 297.1 MB
  
📖 词汇表大小对比:
  best_model           |██████████████████████████████████████████████████| 358 词
  
🔤 词汇构成分析:
  🏷️ 特殊标记     |█████                                            |   5 ( 1.4%)
  🇩🇪 德语词汇     |████████████                                     |  43 (12.0%)
  🇺🇸 英语词汇     |████                                             |  15 ( 4.2%)
  ❓ 其他词汇     |█████████████████████████████████████████████████| 295 (82.4%)
```

### 3. 流程图生成器 (`liuchengtu.py`)

生成项目的技术流程图：

```bash
# 生成项目流程图
python liuchengtu.py

# 将生成: multilingual_nmt_process_en_bigger_font.png
```

---

## 📁 项目结构说明

### 核心文件
```
SemLing-MNMT-main/
├── neural_translator.py           # 🔥 主要翻译器
├── model_analysis_simple.py       # 📊 模型分析工具
├── liuchengtu.py                  # 📈 流程图生成
├── multilingual_nmt_process_en_bigger_font.png  # 📊 技术流程图
└── README.md                      # 📖 项目说明
```

### 模型文件
```
checkpoints_bidirectional/
├── best_model.pt                  # 🥇 主力模型 (519MB, 47.1M参数)

checkpoints_clean/
├── best_model_fixed.pt            # 🔧 修复版本
└── best_model.pt                  # 📦 清理版本

checkpoints_improved_pytorch/
├── best_model.pt                  # ⚡ 改进版本
├── checkpoint_epoch_*.pt          # 📚 训练检查点
```

### 数据和翻译结果
```
data/
├── raw/                           # 原始数据
├── fairseq/                       # 预处理数据
└── augmented/                     # 增强数据

translations/
├── generation_output.txt          # 生成日志
├── references.txt                 # 参考翻译
└── translations.txt               # 翻译结果
```

---

## 🎛️ 高级使用

### 1. 自定义模型配置

编辑 `neural_translator.py` 中的模型加载优先级：

```python
# 在 _load_resources 方法中修改模型路径优先级
model_paths = [
    'checkpoints_bidirectional/best_model.pt',        # 最优先
    'checkpoints_clean/best_model_fixed.pt',          # 备选1
    'checkpoints_improved_pytorch/best_model.pt',     # 备选2
    # 添加你的模型路径...
]
```

### 2. 批量翻译脚本

创建批量翻译脚本 `batch_translate.py`：

```python
#!/usr/bin/env python3
from neural_translator import NeuralTranslator

def batch_translate_file(input_file, output_file):
    translator = NeuralTranslator()
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            text = line.strip()
            if text:
                translation, detected_lang, strategy = translator.translate(text)
                f_out.write(f"{translation}\n")
                print(f"{detected_lang}: {text} -> {translation}")

# 使用示例
if __name__ == "__main__":
    batch_translate_file('input.txt', 'output.txt')
```

### 3. 集成到其他项目

```python
# 简单集成示例
from neural_translator import NeuralTranslator

# 初始化翻译器
translator = NeuralTranslator()

# 翻译单句
def translate_text(text):
    translation, lang, strategy = translator.translate(text)
    return translation

# 在你的项目中使用
result = translate_text("Hallo Welt")
print(result)  # 输出: Hello World
```

---

## 📊 性能基准

### 模型对比

| 模型版本 | 文件大小 | 参数量 | 词汇量 | 推荐使用场景 |
|---------|---------|--------|--------|-------------|
| **bidirectional** | 519.3MB | 47.1M | 358 | 🥇 **生产环境**，最高质量 |
| improved_pytorch | 91.8MB | 8.9M | 251 | ⚡ **平衡版本**，速度与质量兼顾 |
| clean | 3.9MB | 1.0M | 155 | 📱 **轻量版本**，资源受限环境 |

### 翻译质量示例

| 德语输入 | 神经翻译 | 规则翻译 |
|---------|----------|----------|
| "Guten Morgen" | "Good morning" | "Good morning" |
| "Wie geht es Ihnen?" | "How are you?" | "How goes it you?" |
| "Das ist ein Fehler" | "This is an error" | "That is a error" |

---

## 🐛 常见问题与解决

### 1. 模型加载失败

**问题**: `❌ 所有模型加载失败，将仅使用规则翻译`

**解决方案**:
```bash
# 检查模型文件是否存在
ls -la checkpoints_*/

# 检查模型文件完整性
python -c "import torch; print(torch.load('checkpoints_bidirectional/best_model.pt', map_location='cpu').keys())"

# 如果模型损坏，删除并重新获取
rm checkpoints_bidirectional/best_model.pt
# 重新下载或复制正确的模型文件
```

### 2. 内存不足

**问题**: 运行时内存不足

**解决方案**:
```python
# 在 neural_translator.py 中修改设备设置
self.device = torch.device('cpu')  # 强制使用CPU

# 或者使用较小的模型
model_paths = [
    'checkpoints_clean/best_model.pt',  # 使用较小的模型
]
```

### 3. 依赖问题

**问题**: 导入错误

**解决方案**:
```bash
# 安装基础依赖
pip install torch

# 如果需要GPU支持
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 检查安装
python -c "import torch; print(torch.__version__)"
```

---

## 🎓 使用教程

### 入门教程

#### 第1步：环境准备
```bash
# 确保Python 3.7+
python --version

# 安装PyTorch
pip install torch
```

#### 第2步：运行翻译器
```bash
python neural_translator.py
```

#### 第3步：开始翻译
```
欢迎使用神经双向翻译器！
支持德语⇄英语双向翻译

输入文本 (输入'quit'退出): Hallo
🇩🇪→🇺🇸 神经翻译: Hello
✨ 检测语言: de | 翻译策略: neural

输入文本 (输入'quit'退出): Good morning
🇺🇸→🇩🇪 神经翻译: Guten Morgen  
✨ 检测语言: en | 翻译策略: neural
```

```

#### 自定义词典
在 `neural_translator.py` 中修改规则翻译词典：

```python
# 扩展德语→英语词典
self.de_to_en.update({
    'computer': 'computer',
    'internet': 'internet',
    'software': 'software',
    # 添加更多词汇...
})
```

---

## 🔍 技术架构

### 核心组件架构

```
神经翻译器 (NeuralTranslator)
├── 语言检测器 (LanguageDetector)     # 自动识别德语/英语
├── 神经网络模型 (PyTorch Model)      # Transformer架构
├── 规则翻译器 (SimpleRuleTranslator) # 备用翻译策略
└── 交互界面 (Interactive Mode)      # 用户交互层
```

## 📞 支持与反馈

### 技术支持
- **问题反馈**: 通过项目Issues提交
- **使用讨论**: 项目Discussions区域  
- **代码贡献**: 欢迎Pull Requests

### 项目状态
- ✅ **核心功能**: 完全可用
- ✅ **模型加载**: 多版本支持
- ✅ **文档完善**: 详细说明
- 🔄 **持续改进**: 欢迎反馈

### 许可协议
本项目采用开源协议，欢迎学习和使用。

---

**现在就开始体验高质量的德英双向翻译吧！** 🚀

```bash
python neural_translator.py
``` 