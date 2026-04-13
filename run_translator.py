#!/usr/bin/env python3

from neural_translator_improved import NeuralTranslator

# 创建翻译器实例
translator = NeuralTranslator()

print("欢迎使用神经双向翻译器！")
print("支持德语⇄英语双向翻译")
print("输入'quit'退出程序")
print()

while True:
    # 获取用户输入
    user_input = input("输入文本: ")
    
    # 检查是否退出
    if user_input.lower() == 'quit':
        print("翻译器已退出，再见！")
        break
    
    # 翻译
    translation, detected_lang, tgt_lang, strategy = translator.translate(user_input)
    
    # 显示结果
    if detected_lang == 'de' and tgt_lang == 'en':
        print(" 🇩🇪→🇺🇸 " + strategy + "翻译: " + translation)
    else:
        print(" 🇺🇸→🇩🇪 " + strategy + "翻译: " + translation)
    print(" ✨ 检测语言: " + detected_lang + " | 目标语言: " + tgt_lang + " | 翻译策略: " + strategy)
    print()