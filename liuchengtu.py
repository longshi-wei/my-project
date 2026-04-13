#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
流程图生成器 - liuchengtu.py
用于生成项目的技术流程图
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_flowchart():
    """创建项目技术流程图"""
    # 设置画布大小
    fig, ax = plt.subplots(figsize=(16, 12))
    plt.title('SemLing-MNMT 技术流程图', fontsize=16, fontweight='bold')
    plt.axis('off')
    
    # 定义颜色
    colors = {
        'input': '#E3F2FD',
        'process': '#E8F5E8',
        'model': '#FFF3E0',
        'output': '#F3E5F5',
        'decision': '#FFFDE7',
    }
    
    # 定义节点位置
    nodes = {
        'input': (0.5, 0.9),
        'lang_detect': (0.3, 0.75),
        'model_check': (0.7, 0.75),
        'neural_model': (0.5, 0.6),
        'rule_model': (0.5, 0.45),
        'output': (0.5, 0.3),
        'interactive': (0.5, 0.15),
    }
    
    # 绘制节点
    def draw_node(ax, center, width, height, text, color):
        """绘制节点"""
        rect = patches.Rectangle(
            (center[0] - width/2, center[1] - height/2),
            width, height,
            linewidth=2,
            edgecolor='black',
            facecolor=color
        )
        ax.add_patch(rect)
        plt.text(center[0], center[1], text, ha='center', va='center', fontsize=12)
    
    def draw_decision_node(ax, center, width, height, text, color):
        """绘制决策节点"""
        polygon = patches.RegularPolygon(
            center, 4, radius=width/2, orientation=np.pi/4,
            linewidth=2,
            edgecolor='black',
            facecolor=color
        )
        ax.add_patch(polygon)
        plt.text(center[0], center[1], text, ha='center', va='center', fontsize=12)
    
    def draw_arrow(ax, start, end, text=None):
        """绘制箭头"""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        ax.arrow(
            start[0], start[1], dx, dy,
            head_width=0.03, head_length=0.05,
            fc='black', ec='black', linewidth=1.5
        )
        if text:
            mid_x = start[0] + dx/2
            mid_y = start[1] + dy/2
            plt.text(mid_x, mid_y, text, ha='center', va='center', fontsize=10, bbox=dict(facecolor='white', alpha=0.7))
    
    # 绘制各个节点
    draw_node(ax, nodes['input'], 0.4, 0.15, '输入文本', colors['input'])
    draw_node(ax, nodes['lang_detect'], 0.3, 0.15, '语言检测', colors['process'])
    draw_decision_node(ax, nodes['model_check'], 0.3, 0.15, '模型可用?', colors['decision'])
    draw_node(ax, nodes['neural_model'], 0.3, 0.15, '神经翻译', colors['model'])
    draw_node(ax, nodes['rule_model'], 0.3, 0.15, '规则翻译', colors['model'])
    draw_node(ax, nodes['output'], 0.4, 0.15, '翻译结果', colors['output'])
    draw_node(ax, nodes['interactive'], 0.4, 0.15, '交互式界面', colors['process'])
    
    # 绘制箭头
    draw_arrow(ax, nodes['input'], nodes['lang_detect'], '自动检测')
    draw_arrow(ax, nodes['lang_detect'], nodes['model_check'])
    draw_arrow(ax, nodes['model_check'], nodes['neural_model'], '是')
    draw_arrow(ax, nodes['model_check'], nodes['rule_model'], '否')
    draw_arrow(ax, nodes['neural_model'], nodes['output'])
    draw_arrow(ax, nodes['rule_model'], nodes['output'])
    draw_arrow(ax, nodes['output'], nodes['interactive'])
    draw_arrow(ax, nodes['interactive'], nodes['input'], '循环')
    
    # 保存图表
    plt.tight_layout()
    plt.savefig('multilingual_nmt_process_en_bigger_font.png', dpi=300, bbox_inches='tight')
    print("✅ 流程图生成成功: multilingual_nmt_process_en_bigger_font.png")

if __name__ == "__main__":
    create_flowchart()