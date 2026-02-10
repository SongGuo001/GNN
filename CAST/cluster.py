import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans


def get_clustered_centers(features, y, train_mask, num_prototypes=1, normalize=True):
    """
    对每个类别的训练数据进行聚类，返回所有聚类中心。

    Args:
        features: [N, F] APPNP传播后的特征 (Diffusion)
        y: [N] 标签
        train_mask: [N] 训练集掩码
        num_prototypes: int, 期望每个类聚出几个中心
        normalize: bool, 是否在聚类前进行归一化

    Returns:
        all_centers: [Total_Centers, F] 所有的中心点
        center_labels: [Total_Centers] 每个中心点对应的类别标签 (用于后续索引)
    """
    device = features.device

    # 转为 CPU Numpy 进行 sklearn 计算
    if normalize:
        features = F.normalize(features, p=2, dim=1)

    features_np = features.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()
    train_mask_np = train_mask.detach().cpu().numpy()

    all_centers_list = []
    center_labels_list = []

    num_classes = int(y.max()) + 1

    print(f"--- Starting K-Means Clustering per Class (Max K={num_prototypes}) ---")

    for c in range(num_classes):
        c_mask = train_mask_np & (y_np == c)
        c_features = features_np[c_mask]
        num_samples = c_features.shape[0]

        if num_samples == 0:
            print(f"Warning: Class {c} has NO samples. Skipping.")
            continue

        real_k = min(num_prototypes, num_samples)

        if real_k > 0:
            if real_k == 1:
                centers = np.mean(c_features, axis=0, keepdims=True)
            else:
                kmeans = KMeans(n_clusters=real_k, random_state=42, n_init=10)
                kmeans.fit(c_features)
                centers = kmeans.cluster_centers_

            if normalize:
                norms = np.linalg.norm(centers, axis=1, keepdims=True)
                norms[norms == 0] = 1.0  # 防止除零
                centers = centers / norms

            all_centers_list.append(torch.tensor(centers, dtype=torch.float32))
            center_labels_list.extend([c] * real_k)


    if len(all_centers_list) == 0:
        return None, None

    all_centers = torch.cat(all_centers_list, dim=0).to(device)
    center_labels = torch.tensor(center_labels_list, dtype=torch.long, device=device)

    return all_centers, center_labels


def predict_with_multiple_prototypes(unlabel_features, centers, center_labels):
    """
    Args:
        unlabel_features: [M, F]
        centers: [Total_Centers, F]
        center_labels: [Total_Centers] 记录了每个中心属于哪个类
    """
    unlabel_features = F.normalize(unlabel_features, p=2, dim=1)
    sim_matrix = torch.mm(unlabel_features, centers.t())
    max_sim_values, best_center_indices = sim_matrix.max(dim=1)
    predicted_labels = center_labels[best_center_indices]

    return max_sim_values, predicted_labels