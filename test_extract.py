#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试markdown内容提取
"""

def simple_extract_content(markdown_file):
    """
    简单的内容提取函数
    """
    try:
        with open(markdown_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # 合并段落
        paragraphs = []
        current_paragraph = []

        for line in lines:
            line = line.strip()
            if line:  # 如果不是空行
                current_paragraph.append(line)
            elif current_paragraph:  # 如果是空行且当前段落不为空
                p = ' '.join(current_paragraph)
                paragraphs.append(p)
                current_paragraph = []

        # 添加最后一个段落
        if current_paragraph:
            paragraphs.append(' '.join(current_paragraph))

        # 清理段落内容
        cleaned_paragraphs = []
        for p in paragraphs:
            # 跳过空段落、标题行、代码块标记
            if not p or p.startswith('#') or p.strip() in ['```', '---', '___']:
                continue

            # 清理特殊字符
            import re
            p = re.sub(r'\^(\d+)', r'[\1]', p)  # 将 ^1 转换为 [1]
            p = re.sub(r'`+', '', p)  # 移除代码块标记
            p = re.sub(r'✉.*$', '', p)  # 移除邮箱信息
            p = re.sub(r'\(?\^(\d+)\)?', r'[\1]', p)  # 将 (^1) 转换为 [1]
            p = re.sub(r'[^\x00-\x7F]+', '', p)  # 移除非ASCII字符
            p = re.sub(r'\s+', ' ', p)  # 规范化空白字符
            p = p.strip()

            # 确保段落有实际内容
            if len(p.strip('- *#')) > 0:
                cleaned_paragraphs.append(p)

        return cleaned_paragraphs

    except Exception as e:
        print(f"❌ 提取文件内容时出错: {markdown_file}")
        print(f"   错误信息: {str(e)}")
        return []

if __name__ == "__main__":
    paragraphs = simple_extract_content('markdown/PMC11324377.md')
    print(f"找到 {len(paragraphs)} 个段落:")

    for i, p in enumerate(paragraphs[:5], 1):
        print(f"\n段落 {i}:")
        print(p[:300] + "..." if len(p) > 300 else p)

    if len(paragraphs) > 5:
        print(f"\n... 还有 {len(paragraphs)-5} 个段落 ...")

    # 将结果保存到一个新的markdown文件
    with open('markdown/PMC11324377_extracted.md', 'w', encoding='utf-8') as f:
        f.write("# 提取的内容\n\n")
        for i, p in enumerate(paragraphs, 1):
            f.write(f"## 段落 {i}\n\n")
            f.write(f"{p}\n\n")

    print(f"\n✅ 提取的内容已保存到: markdown/PMC11324377_extracted.md")
