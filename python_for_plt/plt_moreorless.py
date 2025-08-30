import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 设置全局字体大小
plt.rcParams['font.size'] = 25

# 数据
data = {
    'model_name': [
        'RoBERTa', 'finance-embeddings', 'SimCSE-BERT-unsup', 'MiniLM-L6',
        'MPNet', 'gte-Qwen2-7B-instruct', 'Linq-Embed-Mistral', 'Qwen3-Embedding-8B',
        'SFR-Embedding-Mistral', 'e5-mistral-7b-instruct', 'NV-Embed-v2',
        'Fin-E5', 'text-embedding-3-small'
    ],
    'question_greater_with_finance_accuracy': [
        304, 247, 240, 267, 304, 335, 309, 300, 313, 318, 324, 295, 297
    ],
    'question_less_with_finance_accuracy': [
        204, 287, 273, 239, 211, 179, 205, 237, 208, 197, 197, 222, 230
    ]
}
total_samples = 500

# 计算准确率（百分比）

# 创建DataFrame
df = pd.DataFrame(data)

df['greater_accuracy'] = df['question_greater_with_finance_accuracy'] / total_samples * 100
df['less_accuracy'] = df['question_less_with_finance_accuracy'] / total_samples * 100

# 设置颜色（RGB值除以255转换为0-1范围）
green_color = (66/255, 123/255, 114/255)  # 绿色
purple_color = (209/255, 200/255, 218/255)  # 紫色

# 创建图表
plt.figure(figsize=(20, 12))

# 设置柱形图的位置
x = np.arange(len(df))
width = 0.35  # 柱形宽度

# 使用plt.bar绘制柱形图
bars1 = plt.bar(x - width/2, df['greater_accuracy'], 
               width, label='Greater Task', color=green_color)
bars2 = plt.bar(x + width/2, df['less_accuracy'], 
               width, label='Less Task', color=purple_color)

# 设置标题和标签
# plt.xlabel('Model Name', fontweight='bold')
# plt.ylabel('Accuracy', fontweight='bold')
# plt.title('Model Performance on Greater vs Less Tasks', fontsize=28, fontweight='bold', pad=20)

# 设置x轴刻度
plt.xticks(x, df['model_name'], rotation=45, ha='right')

# 添加图例
plt.legend(fontsize=25)

# 在柱子上添加数值标签
def add_value_labels(bars):
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{int(height)}', ha='center', va='bottom', fontsize=25)

add_value_labels(bars1)
add_value_labels(bars2)

# 添加网格
plt.grid(axis='y', alpha=0.3, linestyle='--')

# 调整y轴范围
plt.ylim(30, 80)  # 根据实际数据范围调整

# 调整布局
plt.tight_layout()

# # 显示图表
# plt.show()

# 保存图表
plt.savefig('model_performance_lessorgreat.pdf', bbox_inches='tight')