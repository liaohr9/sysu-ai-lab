import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

from dataSet.dataSet import Dataset
from dataSet.dataLoader import DataLoader
from models.computeGraph import Node
from models.mlp import MLP

from tqdm import tqdm

task_path = r'C:\Users\19912\Desktop\AI\MLP\code\output\2025-04-26-13-07-19'


# 读取数据
data_path = r'C:\Users\19912\Desktop\AI\MLP\code\data\MLP_data.csv'
data = pd.read_csv(data_path)

features = data[['longitude', 'latitude', 'housing_age', 'homeowner_income']].values
target = data['house_price'].values

# PCA 降到2维
pca = PCA(n_components=2)
features_pca = pca.fit_transform(features)

# 可视化：一左一右并排输出
fig = plt.figure(figsize=(20, 8))

# 左图：X, Y 为降维后的特征，Z 为房价
ax1 = fig.add_subplot(121, projection='3d')
sc1 = ax1.scatter(
    features_pca[:, 0], 
    features_pca[:, 1], 
    target,               # Z轴是房价
    c=target,             # 颜色也用房价来表示
    cmap='viridis', 
    s=30,
    alpha=0.8
)
ax1.set_title("PCA (2D) Features with GT price as Z")
ax1.set_xlabel("Principal Component 1")
ax1.set_ylabel("Principal Component 2")
ax1.set_zlabel("House Price")
fig.colorbar(sc1, ax=ax1, label="House Price")

# 加载模型
model = MLP(4, [128, 32], 1)
model.load(task_path + '/best_model.npz')

# 加载归一化参数
features_normalizer = np.load(task_path + '/features_normalizer.npz')
f_mean = features_normalizer['mean']
f_std = features_normalizer['std']
target_normalizer = np.load(task_path + '/target_normalizer.npz')
t_mean = target_normalizer['mean']
t_std = target_normalizer['std']


# 计算模型输出
nfeatures = (features - f_mean) / f_std
model_output = []
for nfeature in nfeatures:
    nfeature = nfeature.reshape(1, -1)
    pred = model(nfeature)
    model_output.append(pred.data * t_std + t_mean)
    
model_output = np.array(model_output).reshape(-1)

# 右图：X, Y 为降维后的特征，Z 为模型输出
ax2 = fig.add_subplot(122, projection='3d')
sc2 = ax2.scatter(
    features_pca[:, 0], 
    features_pca[:, 1], 
    model_output,        # Z轴是模型输出
    c=model_output,      # 颜色也用模型输出来表示
    cmap='plasma', 
    s=30,
    alpha=0.8
)
ax2.set_title("PCA (2D) Features with pred price as Z")
ax2.set_xlabel("Principal Component 1")
ax2.set_ylabel("Principal Component 2")
ax2.set_zlabel("Model Output")
fig.colorbar(sc2, ax=ax2, label="Model Output")

plt.tight_layout()
plt.savefig(task_path + '/pca_features.png', dpi=300)
# plt.show()



loss = np.load(task_path + '/loss.npz')
training_loss = loss['training_loss']
testing_loss = loss['testing_loss']

# 可视化训练和测试损失
plt.figure(figsize=(10, 6))
plt.plot(training_loss, label='Training Loss', color='blue', linewidth=2)
plt.plot(testing_loss, label='Testing Loss', color='orange', linewidth=2)
plt.title("Training and Testing Loss Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.5)
plt.tight_layout()
plt.savefig(task_path + '/loss.png', dpi=300)
# plt.show()

# 画出各个四个特征两两对房价的散点图

# 可视化：四个原始特征，两两组合，共6张散点图
# 横轴是特征1，纵轴是特征2，点的颜色用真实房价表示
feature_names = ['longitude', 'latitude', 'housing_age', 'homeowner_income']
feature_pairs = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, (i, j) in enumerate(feature_pairs):
    sc = axes[idx].scatter(
        features[:, i],
        features[:, j],
        c=target,
        cmap='viridis',
        s=30,
        alpha=0.8
    )
    axes[idx].set_xlabel(feature_names[i])
    axes[idx].set_ylabel(feature_names[j])
    axes[idx].set_title(f'{feature_names[i]} vs {feature_names[j]}')

# fig.colorbar(sc, ax=axes.tolist(), shrink=0.7, label='House Price')
plt.suptitle('Feature Pairs Colored by House Price', fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(task_path + '/feature_pairs.png', dpi=300)
# plt.show()


# 可视化：四个原始特征，两两组合，共6张散点图
# 横轴是特征1，纵轴是特征2，点的颜色用模型预测房价表示
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, (i, j) in enumerate(feature_pairs):
    sc = axes[idx].scatter(
        features[:, i],
        features[:, j],
        c=model_output,    # 这次用模型输出
        cmap='plasma',     # 换个色盘也可以，看得更清楚
        s=30,
        alpha=0.8
    )
    axes[idx].set_xlabel(feature_names[i])
    axes[idx].set_ylabel(feature_names[j])
    axes[idx].set_title(f'{feature_names[i]} vs {feature_names[j]}')

# fig.colorbar(sc, ax=axes.tolist(), shrink=0.7, label='Model Output')
plt.suptitle('Feature Pairs Colored by Model Output', fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(task_path + '/feature_pairs_pred.png', dpi=300)
# plt.show()





# import numpy as np
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# from tqdm import tqdm

# # 1. 生成规则网格（longitude, latitude, housing_age, homeowner_income）
# longitude_range = np.linspace(data['longitude'].min(), data['longitude'].max(), 10)
# latitude_range = np.linspace(data['latitude'].min(), data['latitude'].max(), 10)
# housing_age_range = np.linspace(data['housing_age'].min(), data['housing_age'].max(), 10)
# homeowner_income_range = np.linspace(data['homeowner_income'].min(), data['homeowner_income'].max(), 10)

# # 2. 四维meshgrid
# grid = np.meshgrid(
#     longitude_range, 
#     latitude_range, 
#     housing_age_range, 
#     homeowner_income_range, 
#     indexing='ij'   # 注意这里要加 indexing='ij'，否则后面顺序错乱
# )

# features_grid = np.stack(grid, axis=-1).reshape(-1, 4)

# # 3. 归一化
# features_grid_normalized = (features_grid - f_mean) / f_std

# # 4. 预测
# model_output_grid = []
# for nfeature in tqdm(features_grid_normalized):
#     nfeature = nfeature.reshape(1, -1)
#     pred = model(nfeature)
#     model_output_grid.append(pred.data * t_std + t_mean)
# model_output_grid = np.array(model_output_grid).reshape(-1)

# # 5. 用PCA降维 (注意：用之前fit好的pca，不要重新fit！！！)
# pca_features_grid = pca.transform(features_grid)

# # 6. 重建网格 (因为现在pca后的数据是乱序的)
# pca1 = pca_features_grid[:, 0]
# pca2 = pca_features_grid[:, 1]

# # 手动构建规则网格
# # 这里根据 longitude, latitude 变化最慢的顺序来reshape
# pca1_unique = np.unique(pca1)
# pca2_unique = np.unique(pca2)

# pca1_grid, pca2_grid = np.meshgrid(
#     np.linspace(pca1.min(), pca1.max(), int(np.cbrt(len(pca1)))), 
#     np.linspace(pca2.min(), pca2.max(), int(np.cbrt(len(pca2))))
# )

# # 因为你直接meshgrid是不对的，需要用 scipy 的 griddata 来插值成曲面！！
# from scipy.interpolate import griddata

# print("插值ing...")

# Z_grid = griddata(
#     points=(pca1, pca2),
#     values=model_output_grid,
#     xi=(pca1_grid, pca2_grid),
#     method='cubic'  # 三次样条插值，更平滑
# )

# # 7. 画曲面图
# fig = plt.figure(figsize=(10, 8))
# ax = fig.add_subplot(111, projection='3d')

# surf = ax.plot_surface(
#     pca1_grid, pca2_grid, Z_grid,
#     cmap='viridis',
#     edgecolor='none',
#     alpha=0.8
# )

# ax.set_title("PCA (2D) Features with pred price as Surface")
# ax.set_xlabel("Principal Component 1")
# ax.set_ylabel("Principal Component 2")
# ax.set_zlabel("Model Output")
# fig.colorbar(surf, ax=ax, label="Model Output")
# plt.tight_layout()
# # plt.savefig(task_path + '/pca_surface.png', dpi=300)
# plt.show()
