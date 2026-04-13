import rarfile
import os

# 遍历所有 RAR 文件
for file in os.listdir('.'):
    if file.endswith('.rar'):
        print(f'\n=== Checking {file} ===')
        try:
            rf = rarfile.RarFile(file)
            print('Files inside:')
            for f in rf.namelist():
                print(f)
            rf.close()
        except Exception as e:
            print(f'Error: {e}')
            
        # 尝试解压
        print('\nAttempting to extract...')
        try:
            rf = rarfile.RarFile(file)
            rf.extractall('.')
            print(f'Successfully extracted {file}')
            rf.close()
        except Exception as e:
            print(f'Extraction error: {e}')