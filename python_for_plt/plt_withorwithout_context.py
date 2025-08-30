import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Data with context vs. without context comparison
data = {
    'model_name': ['RoBERTa', 'finance-embeddings', 'SimCSE-BERT-unsup',
                  'MiniLM-L6', 'MPNet', 'gte-Qwen2-7B-instruct', 
                  'Linq-Embed-Mistral', 'Qwen3-Embedding-8B', 'SFR-Embedding-Mistral',
                  'e5-mistral-7b-instruct', 'NV-Embed-v2', 'Fin-E5', 'text-embedding-3-small'],
    'with_context': [0.508, 0.534, 0.513, 0.506, 0.515, 
                    0.514, 0.514, 0.537, 0.521, 0.515, 0.521, 0.517, 0.527],
    'without_context': [0.487, 0.509, 0.506, 0.515, 0.505,
                       0.577, 0.546, 0.578, 0.539, 0.539, 0.575, 0.526, 0.510]
}

df = pd.DataFrame(data)

# Convert to percentage (multiply by 100)
df['with_context'] = df['with_context'] * 100
df['without_context'] = df['without_context'] * 100

# Create figure
plt.figure(figsize=(16, 10))

# Define colors - 使用指定的RGB颜色
pink_color = (252/255, 157/255, 154/255)  # RGB(252,157,154) 粉色
green_color = (131/255, 175/255, 155/255)  # RGB(131,175,155) 绿色

# Set bar positions and width
bar_width = 0.35
x = np.arange(len(df['model_name']))

# Create grouped bars
plt.bar(x - bar_width/2, df['with_context'], 
        width=bar_width, color=pink_color, label='With Context', edgecolor='black', linewidth=0.5)
plt.bar(x + bar_width/2, df['without_context'], 
        width=bar_width, color=green_color, label='Without Context', edgecolor='black', linewidth=0.5)


plt.xticks(x, df['model_name'], rotation=45, ha='right', fontsize=25)

# 设置y轴刻度字体大小
plt.yticks([45, 50, 55, 60, 65], fontsize=25)

# Add legend - 增大字体
plt.legend(fontsize=25, loc='upper right',)

# Add grid lines
plt.grid(True, axis='y', linestyle=':', alpha=0.7)

# Set y-axis limits to show differences clearly
plt.ylim(45, 65)

# Add value labels on top of bars - 只显示整数
for i in x:
    plt.text(i - bar_width/2, df['with_context'][i] + 0.3, 
             f'{int(df["with_context"][i])}',  # 只显示整数
             ha='center', va='bottom', fontsize=25)
    plt.text(i + bar_width/2, df['without_context'][i] + 0.3, 
             f'{int(df["without_context"][i])}',  # 只显示整数
             ha='center', va='bottom', fontsize=25)


# Add horizontal line at 50 for reference
plt.axhline(y=50, color='gray', linestyle='--', alpha=0.5)

# # 添加标题
# plt.title('Context vs. No Context Accuracy Comparison', fontsize=26, fontweight='bold', pad=20)

# Adjust layout
plt.tight_layout()

# Save and show plot
plt.savefig('with_without_context_accuracy.pdf', dpi=300, bbox_inches='tight')

# plt.show()