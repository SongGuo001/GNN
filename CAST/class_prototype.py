import numpy as np
import scipy.sparse as sp
from scipy.sparse import csc_matrix
from torch_geometric.utils import add_remaining_self_loops, add_self_loops
from torch_scatter import scatter_add
from torch_sparse import spmm
import torch
from torch_geometric.utils import add_remaining_self_loops
from torch_scatter import scatter_add


def graph_view_augment(x, edge_index, feat_drop_prob=0.2, edge_drop_prob=0.2):
    """
    图对比学习的视图增强：特征丢弃 + 边丢失

    Args:
        x (Tensor): 节点特征, [N, F]
        edge_index (Tensor): 图的边, [2, E]
        feat_drop_prob (float): 特征丢弃概率
        edge_drop_prob (float): 边丢弃概率

    Returns:
        (x1, edge_index1), (x2, edge_index2): 两个增强视图
    """

    def drop_feature(x, drop_prob):
        drop_mask = torch.rand_like(x, dtype=torch.float) > drop_prob
        return x * drop_mask

    def drop_edge(edge_index, drop_prob):
        E = edge_index.size(1)
        keep_mask = torch.rand(E, device=edge_index.device) > drop_prob
        return edge_index[:, keep_mask]

    # ---- 第一视图 ----
    x1 = drop_feature(x, feat_drop_prob)
    edge_index1 = drop_edge(edge_index, edge_drop_prob)


    return x1, edge_index1


def get_confidence(output, with_softmax=False):
    if not with_softmax:
        output = torch.softmax(output, dim=1)

    confidence, pred_label = torch.max(output, dim=1)
    return confidence, pred_label


def edge_index_to_sparse_mx(edge_index, num_nodes):
    edge_weight = np.array([1] * len(edge_index[0]))
    adj = csc_matrix((edge_weight, (edge_index[0], edge_index[1])),
                     shape=(num_nodes, num_nodes)).tolil()
    return adj


def feature_propagation(adj, features, K, alpha):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    features = features.to(device)
    adj = adj.to(device)
    features_prop = features.clone()
    for _ in range(1, K + 1):
        features_prop = torch.sparse.mm(adj, features_prop)
        features_prop = (1 - alpha) * features_prop + alpha * features
    return features_prop.cpu()


def get_weight(class_num_list, is_reweight=True):
    if is_reweight:
        min_number = np.min(class_num_list)
        class_weight_list = [float(min_number) / float(num) for num in class_num_list]
    else:
        class_weight_list = [1. for _ in class_num_list]
    class_weight = torch.tensor(class_weight_list).type(torch.float32)

    return class_weight


def process_adj(adj):
    adj.setdiag(1)
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = normalize_adj(adj)
    adj = sparse_mx_to_torch_sparse_tensor(adj)
    return adj


def normalize_adj(mx):
    """Row-column-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1 / 2).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx).dot(r_mat_inv)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def compute_class_features(features,idx_info):
    #print(idx_info)
    class_features = torch.zeros(len(idx_info),features.shape[1])
    for i in range(len(idx_info)):

        idx = idx_info[i]
        class_features[i,:] = torch.sum(features[idx,:],dim=0)/features[idx,:].size(0)

    return class_features


def gcn_norm(edge_index, edge_weight=None, num_nodes=None, improved=False,
             add_self_loops=True, dtype=None, device=None):
    """
    Return (edge_index, edge_weight) where edge_weight contains symmetric
    normalized weights D^{-1/2} (A+I) D^{-1/2} as in typical GCN normalization.
    dtype should be a torch.dtype (e.g., torch.float32). device should be torch.device.
    """
    fill_value = 2.0 if improved else 1.0
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1

    # If dtype/device not provided, infer from edge_index
    if dtype is None:
        dtype = torch.float32
    if device is None:
        device = edge_index.device if hasattr(edge_index, 'device') else torch.device('cpu')

    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1),), dtype=dtype, device=device)

    if add_self_loops:
        edge_index, tmp_edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value, num_nodes=num_nodes)
        assert tmp_edge_weight is not None
        edge_weight = tmp_edge_weight

    row, col = edge_index[0], edge_index[1]
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)  # degree per target node
    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0.)
    # normalized edge weight for each edge (row,col)
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


def normalize_adjacency(edge_index, num_nodes, dtype=torch.float32, device=None, add_self_loops=True):
    """
    Build a symmetric normalized adjacency (sparse torch tensor).
    Returns a torch.sparse_coo_tensor in row-major form ready for torch.sparse.mm.
    """
    # ensure device
    if device is None:
        device = edge_index.device if hasattr(edge_index, 'device') else torch.device('cpu')

    # call gcn_norm with correct dtype/device via keyword args to avoid arg-order bugs
    edge_index_norm, edge_weight = gcn_norm(
        edge_index,
        edge_weight=None,
        num_nodes=num_nodes,
        improved=False,
        add_self_loops=add_self_loops,
        dtype=dtype,
        device=device
    )

    # Build sparse tensor. edge_index_norm is shape [2, E], edge_weight shape [E]
    # Convert indices to long on correct device
    indices = edge_index_norm.to(device)
    values = edge_weight.to(device)
    sp_adj = torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes), dtype=dtype, device=device)
    # return transpose if you want multiplication to behave as A * X where A rows sum to 1
    return sp_adj.t()


def APPNP_Embedding(x, edge_index, k: int, alpha: float, add_self_loops=True):
    """
    x: [N, F] (torch.Tensor)
    edge_index: [2, E] (torch.LongTensor)
    k: number of propagation steps
    alpha: teleport (restart) prob
    """
    device = x.device
    dtype = x.dtype
    sp_adj = normalize_adjacency(edge_index, num_nodes=x.size(0), dtype=dtype, device=device, add_self_loops=add_self_loops)
    x_0 = x.clone()
    for _ in range(k):
        # use torch.sparse.mm which expects sparse @ dense
        x = (1.0 - alpha) * torch.sparse.mm(sp_adj, x) + alpha * x_0
    return x

def SSGC_Embedding(x, edge_index, k: int, alpha: float):
    sp_adj = normalize_adjacency(edge_index, x.size(0))
    ret_x = torch.zeros_like(x)
    tmp_x = x
    for _ in range(k):
        tmp_x = torch.sparse.mm(sp_adj, tmp_x)
        ret_x += (1 - alpha) * tmp_x + alpha * x
    return ret_x / k

