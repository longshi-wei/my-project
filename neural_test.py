#!/usr/bin/env python3

from neural_translator_improved import NeuralTranslator

# 创建翻译器实例
translator = NeuralTranslator()

# 测试句子
test_sentence = "The only limit to our realization of tomorrow is our doubts of today."

# 直接调用翻译器
result = translator.rule_translator.translate(test_sentence, 'en', 'de')

print(f"输入文本: {test_sentence}")
print(f"直接调用规则翻译器的结果: {result}")

# 通过 translate 方法调用
translation, detected_lang, tgt_lang, strategy = translator.translate(test_sentence)

print(f"通过 translate 方法的结果: {translation}")
