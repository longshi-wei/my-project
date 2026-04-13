def _translate_de_en(self, text):
    """德语到英语的翻译"""
    words = re.findall(r'\b\w+\b', text.lower())
    translated_text = text
    
    for word in words:
        if word in self.de_en_dict:
            # 替换所有匹配的单词，保持原始大小写
            pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
            translated_text = pattern.sub(self.de_en_dict[word], translated_text)
    
    return translated_textimport rarfile

# 打开 RAR 文件
rf = rarfile.RarFile('code.rar')

# 列出文件内容
print('Files in code.rar:')
for f in rf.namelist():
    print(f)

# 关闭文件
rf.close()