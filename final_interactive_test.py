#!/usr/bin/env python3

from neural_translator_improved import NeuralTranslator

# 创建翻译器实例
translator = NeuralTranslator()

print("欢迎使用神经双向翻译器！")
print("支持德语⇄英语双向翻译")
print()

# 测试句子
test_sentence = "The only limit to our realization of tomorrow is our doubts of today."

print("输入文本: " + test_sentence)

# 翻译
translation, detected_lang, tgt_lang, strategy = translator.translate(test_sentence)

# 显示结果
if detected_lang == 'de' and tgt_lang == 'en':
    print(" DE→EN " + strategy + "翻译: " + translation)
else:
    print(" EN→DE " + strategy + "翻译: " + translation)
print(" 检测语言: " + detected_lang + " | 目标语言: " + tgt_lang + " | 翻译策略: " + strategy)
print()

print("翻译完成！")
