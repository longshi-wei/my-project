#!/usr/bin/env python3

from neural_translator_improved import SimpleRuleTranslator

# 创建规则翻译器实例
translator = SimpleRuleTranslator()

# 测试单词
test_words = ['the', 'only', 'limit', 'to', 'our', 'realization', 'of', 'tomorrow', 'is', 'our', 'doubts', 'of', 'today']

# 检查英语到德语词典包含情况
print('英语到德语词典包含情况:')
for word in test_words:
    print(f'{word}: {word in translator.en_de_dict} -> {translator.en_de_dict.get(word, "Not found")}')
