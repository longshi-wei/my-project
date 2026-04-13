#!/usr/bin/env python3

from neural_translator_improved import NeuralTranslator

# 创建翻译器实例
translator = NeuralTranslator()

# 测试句子
test_sentence = "The only limit to our realization of tomorrow is our doubts of today."

# 翻译
translation, detected_lang, tgt_lang, strategy = translator.translate(test_sentence)

# 显示结果
print(f"输入文本: {test_sentence}")
print(f"检测语言: {detected_lang}")
print(f"目标语言: {tgt_lang}")
print(f"翻译策略: {strategy}")
print(f"翻译结果: {translation}")
