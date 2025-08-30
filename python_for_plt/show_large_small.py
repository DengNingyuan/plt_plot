import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Updated data with simplified model names
data = {
    'model_name': ['RoBERTa', 'finance-embeddings', 'SimCSE-BERT-unsup',
                  'MiniLM-L6', 'MPNet', 'gte-Qwen2-7B-instruct', 
                  'Linq-Embed-Mistral', 'Qwen3-Embedding-8B', 'SFR-Embedding-Mistral',
                  'e5-mistral-7b-instruct', 'NV-Embed-v2', 'Fin-E5', 'text-embedding-3-small'],
    'question_greater_with_finance_accuracy': [304, 247, 240, 267, 304, 
                                             335, 309, 300, 313, 318, 324, 295, 297],
    'question_less_with_finance_accuracy': [204, 287, 273, 239, 211, 
                                          179, 205, 237, 208, 197, 197, 222, 230]
}

df = pd.DataFrame(data)

# Convert accuracy values by dividing by 5
df['question_greater_with_finance_accuracy'] = df['question_greater_with_finance_accuracy'] / 5
df['question_less_with_finance_accuracy'] = df['question_less_with_finance_accuracy'] / 5

# 将数值四舍五入为整数
df['question_greater_with_finance_accuracy'] = df['question_greater_with_finance_accuracy'].round()
df['question_less_with_finance_accuracy'] = df['question_less_with_finance_accuracy'].round()

# Create figure
plt.figure(figsize=(16, 10))

# Define colors
blue_color = '#3499E9'  # 漂亮的蓝色
green_color = '#46A82B'  # 漂亮的绿色

# Set bar positions and width
bar_width = 0.35
x = np.arange(len(df['model_name']))

# Create grouped bars
plt.bar(x - bar_width/2, df['question_greater_with_finance_accuracy'], 
        width=bar_width, color=blue_color, label='Question Greater', edgecolor='black', linewidth=0.5)
plt.bar(x + bar_width/2, df['question_less_with_finance_accuracy'], 
        width=bar_width, color=green_color, label='Question Less', edgecolor='black', linewidth=0.5)

# Add labels
#plt.ylabel('Accuracy (%)', fontsize=25, labelpad=15)
plt.xticks(x, df['model_name'], rotation=45, ha='right', fontsize=25)

# 设置y轴刻度字体大小
plt.yticks(fontsize=25)

# Add legend
plt.legend(fontsize=25, loc='upper right')

# Add grid lines
plt.grid(True, axis='y', linestyle=':', alpha=0.7)

# Set y-axis limits
plt.ylim(30, 85)

# Add value labels on top of bars - 只显示整数
for i in x:
    plt.text(i - bar_width/2, df['question_greater_with_finance_accuracy'][i] + 0.3, 
             f'{int(df["question_greater_with_finance_accuracy"][i])}',  # 只显示整数
             ha='center', va='bottom', fontsize=25)
    plt.text(i + bar_width/2, df['question_less_with_finance_accuracy'][i] + 0.3, 
             f'{int(df["question_less_with_finance_accuracy"][i])}',  # 只显示整数
             ha='center', va='bottom', fontsize=25)

# Adjust layout
plt.tight_layout()

# Save and show plot
plt.savefig('accuracy_greater_vs_less.pdf', dpi=300, bbox_inches='tight')

# plt.show()