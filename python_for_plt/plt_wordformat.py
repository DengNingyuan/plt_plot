import matplotlib.pyplot as plt
import numpy as np


# 数据
model_names = [
    "RoBERTa", "finance-embeddings", "SimCSE-BERT-unsup", "MiniLM-L6", 
    "MPNet", "gte-Qwen2-7B-instruct", "Linq-Embed-Mistral", "Qwen3-Embedding-8B",
    "SFR-Embedding-Mistral", "e5-mistral-7b-instruct", "NV-Embed-v2", "Fin-E5",
    "text-embedding-3-small"
]

written_scores = [50.5, 52.15, 52.2, 50.55, 51.725, 53.65, 54.125, 56.575, 53.9, 54.825, 56.725, 54.1, 49.95]
number_scores = [50.025, 51.675, 51.1, 50.175, 50.95, 53.85, 52.3, 55.95, 52.675, 52.625, 54.25, 52.025, 51.625]

# 将数值四舍五入为整数
written_scores = [round(score) for score in written_scores]
number_scores = [round(score) for score in number_scores]

# 使用您指定的RGB颜色
blue_color = (144/255, 201/255, 231/255)   # RGB(144, 201, 231)
orange_color = (254/255, 183/255, 5/255)   # RGB(254, 183, 5)

# 创建图形
plt.figure(figsize=(16, 10))

# 设置柱状图位置和宽度
x = np.arange(len(model_names))
width = 0.35

# 绘制柱状图 - 使用指定的RGB颜色
bars1 = plt.bar(x - width/2, written_scores, width, label='WRITTEN', alpha=0.8, color=orange_color, edgecolor='black', linewidth=0.5)
bars2 = plt.bar(x + width/2, number_scores, width, label='NUMBER', alpha=0.8, color=blue_color, edgecolor='black', linewidth=0.5)

# 添加数值标签（显示为整数，去掉小数点）
for bar in bars1:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{int(height)}', ha='center', va='bottom', fontsize=25)  # 改为 f'{int(height)}'

for bar in bars2:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{int(height)}', ha='center', va='bottom', fontsize=25)  # 改为 f'{int(height)}'

# 设置标题和标签（增大字体）
# plt.xlabel('Model Name', fontsize=25, fontweight='bold')
# plt.ylabel('Score', fontsize=25, fontweight='bold')
# plt.title('Model Performance Comparison', fontsize=25, fontweight='bold')

# 设置x轴刻度
plt.xticks(x, model_names, rotation=45, ha='right', fontsize=25)
plt.yticks(fontsize=25)

# 设置y轴范围，确保所有数值标签都能显示完整
plt.ylim(48, max(max(written_scores), max(number_scores)) + 2)

# 添加网格线以便更好地读取数值
plt.grid(axis='y', alpha=0.3)

# 添加图例（增大字体）
plt.legend(fontsize=25, loc='upper right')

# 调整布局
plt.tight_layout()

# 先保存图形，然后再显示
plt.savefig('model_comparison_wordformat.pdf', bbox_inches='tight')  # 对于TACL论文，PDF格式通常更佳

# # 最后显示图形
# plt.show()