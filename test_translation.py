#!/usr/bin/env python3

from neural_translator_improved import NeuralTranslator

# 创建翻译器实例
translator = NeuralTranslator()

print("测试翻译功能")
print("=" * 50)

# 测试句子
test_sentences = [
    "The cat is on the table.",
    "Hello world!",
    "I love you.",
    "Die Katze ist auf dem Tisch.",
    "Hallo Welt!",
    "Ich liebe dich."
]

for sentence in test_sentences:
    print(f"\n输入: {sentence}")
    translation, detected_lang, tgt_lang, strategy = translator.translate(sentence)
    
    if detected_lang == 'de' and tgt_lang == 'en':
        print(f"输出: 🇩🇪→🇺🇸 {strategy}翻译: {translation}")
    else:
        print(f"输出: 🇺🇸→🇩🇪 {strategy}翻译: {translation}")
    print(f"信息: 检测语言={detected_lang} | 目标语言={tgt_lang} | 翻译策略={strategy}")

print("\n" + "=" * 50)
print("测试完成！")