import matplotlib.pyplot as plt
import numpy as np

# 数据
avg_score = [55.9, 52.53076923, 50.58461538, 49.97692308, 
             51.48461538, 51.13846154, 51.14615385, 50.84615385, 61.63076923, 
             58.26153846, 56.28461538, 54.91538462, 51.87692308, 50.50769231, 
             60.61538462, 59.65384615, 50.53076923]

numer = [1, 2, 3, 4, 2, 3, 4, 5, 1, 1, 1, 2, 3, 4, 1, 1, 4]

# 修正数据：移除数值5对应的数据点
indices_to_remove = [i for i, x in enumerate(numer) if x == 5]
avg_score_corrected = [score for i, score in enumerate(avg_score) if i not in indices_to_remove]
numer_corrected = [num for num in numer if num != 5]

# 创建图形 - 使用更适合论文的尺寸
plt.figure(figsize=(10, 7))

# 绘制散点图
plt.scatter(numer_corrected, avg_score_corrected, s=250, alpha=0.8, color='#1E78B5', 
           edgecolors='white', linewidth=1.5, zorder=5, marker='o')

# 计算每个位数对应的平均准确率
unique_numer = sorted(set(numer_corrected))
mean_scores = []
for num in unique_numer:
    indices = [i for i, x in enumerate(numer_corrected) if x == num]
    mean_score = np.mean([avg_score_corrected[i] for i in indices])
    mean_scores.append(mean_score)

# 绘制均值点的折线图（连接均值点）
plt.plot(unique_numer, mean_scores, 'r-', linewidth=3, marker='D', markersize=10, 
         label='Mean Accuracy Trend', zorder=4, markerfacecolor='red', markeredgecolor='black')

# 设置图形属性
plt.xlabel('Number of Significant Numbers ', fontsize=20)
plt.ylabel('Accuracy Score (%)', fontsize=20)
#plt.title('Accuracy vs. Number of Digits', fontsize=25, pad=20)
plt.xticks([1, 2, 3, 4], fontsize=20)
plt.yticks(fontsize=20)
plt.xlim(0.5, 4.5)
#plt.grid(True, alpha=0.3, zorder=1)

# 添加图例
plt.legend(fontsize=20, loc='upper right')

# 调整布局
plt.tight_layout()

# 保存为PDF文件（高质量矢量图）
plt.savefig('scatter_significent_number.pdf', format='pdf', bbox_inches='tight', 
           dpi=300, facecolor='white', edgecolor='none')

print("PDF文件已保存: scatter_significent_number.pdf")

# # 显示图形
# plt.show()

# # 打印统计信息
# print("\n统计信息:")
# for i, num in enumerate(unique_numer):
#     print(f"位数 {num}: 平均准确率 = {mean_scores[i]:.2f}%")
    
# # 计算相关性
# correlation = np.corrcoef(numer_corrected, avg_score_corrected)[0, 1]
# print(f"\n准确率与位数的相关系数: {correlation:.3f}")

# # 计算均值变化的斜率
# if len(unique_numer) > 1:
#     slope = (mean_scores[-1] - mean_scores[0]) / (unique_numer[-1] - unique_numer[0])
#     print(f"均值变化斜率: {slope:.3f} (负值表示准确率随位数增加而下降)")