#!/usr/bin/env python3

from neural_translator_improved import NeuralTranslator

# 创建翻译器实例
translator = NeuralTranslator()

# 测试句子
test_sentence = "The only limit to our realization of tomorrow is our doubts of today."

# 翻译
translation, detected_lang, tgt_lang, strategy = translator.translate(test_sentence)

# 将结果写入文件
with open('translation_result.txt', 'w', encoding='utf-8') as f:
    f.write(f"输入文本: {test_sentence}\n")
    f.write(f"翻译结果: {translation}\n")
    f.write(f"检测语言: {detected_lang}\n")
    f.write(f"目标语言: {tgt_lang}\n")
    f.write(f"翻译策略: {strategy}\n")

print("翻译结果已写入 translation_result.txt 文件")
