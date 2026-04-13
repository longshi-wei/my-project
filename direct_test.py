#!/usr/bin/env python3

from neural_translator_improved import SimpleRuleTranslator

# 创建规则翻译器实例
translator = SimpleRuleTranslator()

# 测试句子
test_sentence = "The only limit to our realization of tomorrow is our doubts of today."

# 直接调用规则翻译器
result = translator.translate(test_sentence, 'en', 'de')

print(f"输入文本: {test_sentence}")
print(f"翻译结果: {result}")
