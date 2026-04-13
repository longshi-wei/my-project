#!/usr/bin/env python3

from neural_translator_improved import NeuralTranslator

# 创建翻译器实例
translator = NeuralTranslator()

# 测试句子
test_sentence = "The only limit to our realization of tomorrow is our doubts of today."

# 翻译
translation, detected_lang, tgt_lang, strategy = translator.translate(test_sentence)

# 直接显示结果
print("翻译结果:")
print(translation)
