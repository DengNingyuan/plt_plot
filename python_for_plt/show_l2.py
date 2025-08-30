import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 数据
data = {
    'Model': ['RoBERTa', 'finance-embeddings', 'SimCSE-BERT-unsup', 'MiniLM-L6', 
             'MPNet', 'gte-Qwen2-7B-instruct', 'Linq-Embed-Mistral', 'Qwen3-Embedding-8B',
             'SFR-Embedding-Mistral', 'e5-mistral-7b-instruct', 'NV-Embed-v2', 
             'Fin-E5', 'text-embedding-3-small'],
    'Original_R2': [0.866308617, 0.466851703, 0.927224449, 1.917004008, 
                   0.917521042, 0.833076152, 0.942332665, 0.84141483,
                   0.927915832, 0.935124248, 0.927915832, 
                   0.913498998, 0.968827655]
}

# 创建DataFrame
df = pd.DataFrame(data)

# 按R²值排序
# df_sorted = df.sort_values('Original_R2', ascending=False)

# # 设置中文字体（如果需要显示中文）
# plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
# plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 创建图表
plt.figure(figsize=(14, 10))

# 创建柱形图
bars = plt.bar(range(len(df)), df['Original_R2'], 
               color=plt.cm.viridis(np.linspace(0, 1, len(df))))

# 设置标题和标签
# plt.title('各模型的原始R²值比较', fontsize=16, fontweight='bold', pad=20)
# plt.xlabel('模型', fontsize=12)
# plt.ylabel('原始R²值', fontsize=12)

# 设置x轴刻度标签
plt.xticks(range(len(df)), df['Model'], rotation=45, ha='right')

# 在柱子上添加数值标签
for i, (bar, value) in enumerate(zip(bars, df['Original_R2'])):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{value:.3f}', ha='center', va='bottom', fontsize=9, rotation=0)

# 添加网格
plt.grid(axis='y', alpha=0.3, linestyle='--')

# 设置y轴范围，确保所有柱子都能显示完整
plt.ylim(0, max(df['Original_R2']) * 1.1)

# 添加参考线（R²=1的参考线）
plt.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, linewidth=1, label='R²=1.0')

# 调整布局
plt.tight_layout()

# 添加图例
plt.legend()

# # 显示图表
# plt.show()

# 可选：保存图表
# plt.savefig('model_r2_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('model_r2_comparison.pdf', bbox_inches='tight')

