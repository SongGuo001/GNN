import torch
import torch.nn.functional as F
from torch_scatter import scatter_add
from torch_geometric.utils import to_dense_batch
import torch.nn as nn


@torch.no_grad()
def similar_matrix_produce(features,new_x,device):
    new_x = new_x.to(device)
    features = features.to(device)
    new_x = F.normalize(new_x)
    features = F.normalize(features)
    similar_matrix = torch.mm(new_x, features.t())
    return similar_matrix


def sampling_idx_individual_dst(class_num_list, idx_info, device):
    # Selecting src & dst nodes
    max_num, n_cls = max(class_num_list), len(class_num_list)
    sampling_list = max_num * torch.ones(n_cls) - torch.tensor(class_num_list)
    new_class_num_list = torch.Tensor(class_num_list).to(device)

    # Compute # of source nodes
    sampling_src_idx =[cls_idx[torch.randint(len(cls_idx),(int(samp_num.item()),))]
                        for cls_idx, samp_num in zip(idx_info, sampling_list)]
    sampling_src_idx = torch.cat(sampling_src_idx)

    # Generate corresponding destination nodes
    prob = torch.log(new_class_num_list.float())/ new_class_num_list.float()
    prob = prob.repeat_interleave(new_class_num_list.long())
    temp_idx_info = torch.cat(idx_info)
    dst_idx = torch.multinomial(prob, sampling_src_idx.shape[0], True)
    dst_idx = dst_idx.cpu()
    sampling_dst_idx = temp_idx_info[dst_idx]

    # Sorting src idx with corresponding dst idx
    sampling_src_idx, sorted_idx = torch.sort(sampling_src_idx)
    sampling_dst_idx = sampling_dst_idx[sorted_idx]

    return sampling_src_idx, sampling_dst_idx

def saliency_mixup(x, sampling_src_idx, sampling_dst_idx, lam,train_node_mask):
    new_src = x[sampling_src_idx.to(x.device), :].clone()
    new_dst = x[sampling_dst_idx.to(x.device), :].clone()
    lam = lam.to(x.device)

    mixed_node = lam * new_src + (1-lam) * new_dst
    similar_matrix = similar_matrix_produce(x[train_node_mask],mixed_node,x.device)
    new_x = torch.cat([x, mixed_node], dim =0)
    return new_x,similar_matrix

@torch.no_grad()
def duplicate_neighbor(total_node, edge_index, sampling_src_idx):
    device = edge_index.device

    # Assign node index for augmented nodes
    row, col = edge_index[0], edge_index[1] 
    row, sort_idx = torch.sort(row)
    col = col[sort_idx] 
    degree = scatter_add(torch.ones_like(row), row)
    new_row =(torch.arange(len(sampling_src_idx)).to(device)+ total_node).repeat_interleave(degree[sampling_src_idx])
    temp = scatter_add(torch.ones_like(sampling_src_idx), sampling_src_idx).to(device)

    # Duplicate the edges of source nodes
    node_mask = torch.zeros(total_node, dtype=torch.bool)
    unique_src = torch.unique(sampling_src_idx)
    node_mask[unique_src] = True
    node_mask = node_mask.to(device)
    row_mask = node_mask[row]
    edge_mask = col[row_mask] 
    b_idx = torch.arange(len(unique_src)).to(device).repeat_interleave(degree[unique_src])
    edge_dense, _ = to_dense_batch(edge_mask, b_idx, fill_value=-1)
    if len(temp[temp!=0]) != edge_dense.shape[0]:
        cut_num =len(temp[temp!=0]) - edge_dense.shape[0]
        cut_temp = temp[temp!=0][:-cut_num]
    else:
        cut_temp = temp[temp!=0]
    edge_dense  = edge_dense.repeat_interleave(cut_temp, dim=0)
    new_col = edge_dense[edge_dense!= -1]
    inv_edge_index = torch.stack([new_col, new_row], dim=0)
    new_edge_index = torch.cat([edge_index, inv_edge_index], dim=1)

    return new_edge_index

def neighbor_sampling(total_node, edge_index, sampling_src_idx, sampling_dst_idx,similar_matrix,adj,device,alpha,beta,node_index,local_num,train_node_mask=None,):##adj为D-1A归一化矩阵
    ## Exception Handling ##
    device = edge_index.device
    sampling_src_idx = sampling_src_idx.clone().to(device)

    col = edge_index[1]
    degree = scatter_add(torch.ones_like(col), col)
    if len(degree) < local_num:
        degree = torch.cat([degree, degree.new_zeros(local_num - len(degree))], dim=0)
    if train_node_mask is None:
        train_node_mask = torch.ones_like(degree, dtype=torch.bool)
    degree_dist = scatter_add(torch.ones_like(degree[train_node_mask]), degree[train_node_mask]).to(device).type(
        torch.float32)

    max_degree = degree_dist.max().item() + 1

    prob = similar_matrix.softmax(dim=1)
    sim_node_choose = torch.multinomial(prob,1).squeeze().tolist()
    another_node = node_index[sim_node_choose]

    prob = degree_dist.unsqueeze(dim=0).repeat(len(sampling_src_idx), 1)
    aug_degree = torch.multinomial(prob, 1).to(device).squeeze(dim=1)  # (m)
    max_degree = degree.max().item() + 1

    source_adj = adj[sampling_src_idx,:]
    sim_adj = adj[another_node,:]


    row_indices = torch.arange(len(sampling_src_idx), device=device)
    beta_adaptive = similar_matrix[row_indices, sim_node_choose].unsqueeze(1)

    prob = source_adj +  beta_adaptive *sim_adj
    sign_degree = torch.sign(prob).int()
    non_zero_degree = torch.count_nonzero(sign_degree)
    aug_degree = torch.min(aug_degree, non_zero_degree)
    new_neigbors = torch.multinomial(prob,max_degree)

    tgt_index = torch.arange(max_degree).unsqueeze(dim=0).to(device)
    new_col = new_neigbors[(tgt_index - aug_degree.unsqueeze(dim=1) < 0)]
    new_row = (torch.arange(len(sampling_src_idx)).to(device) + total_node)
    new_row = new_row.repeat_interleave(aug_degree)
    inv_edge_index = torch.stack([new_col, new_row], dim=0)
    new_edge_index = torch.cat([edge_index, inv_edge_index], dim=1)

    return new_edge_index

@torch.no_grad()
def sampling_idx_kl_ema(
        class_num_list, idx_info, prev_out_local,
        device, max_flag, temperature, confidence_mix_weight,
        prev_ema_probs=None, ema_alpha=0.2):
    """
    类别采样 + 基于 KL 散度的源节点重要性采样 + EMA 平滑
    """
    n_cls = len(class_num_list)
    max_num = max(class_num_list)
    new_class_num_list = torch.tensor(class_num_list, device=device).long()

    if not max_flag:
        max_num = sum(class_num_list) / n_cls

    pred_probs = F.softmax(prev_out_local, dim=1)

    avg_confidence_vectors = torch.zeros((n_cls, n_cls), device=device)
    idx_ptr = 0
    for i in range(n_cls):
        num_samples = int(new_class_num_list[i])
        if num_samples == 0:
            avg_confidence_vectors[i] = 1.0 / n_cls
            continue
        avg_confidence_vectors[i] = torch.mean(pred_probs[idx_ptr: idx_ptr + num_samples, :], dim=0)
        idx_ptr += num_samples

    if prev_ema_probs is None:
        ema_probs = avg_confidence_vectors.clone()
    else:
        ema_probs = ema_alpha * avg_confidence_vectors + (1 - ema_alpha) * prev_ema_probs

    # 3. 计算每个样本与其所属类别平均分布的 KL 散度作为权重
    # KL(P||Q) = sum(P * log(P/Q))
    sample_weights = []
    idx_ptr = 0
    for i in range(n_cls):
        num_samples = int(new_class_num_list[i])
        if num_samples == 0:
            sample_weights.append(torch.tensor([], device=device))
            continue

        p = pred_probs[idx_ptr: idx_ptr + num_samples, :]
        # 当前类别的平均预测 Q (使用更新后的 EMA 结果更稳定)
        q = ema_probs[i].view(1, -1).expand(num_samples, -1)
        # q =  avg_confidence_vectors[i].view(1, -1).expand(num_samples, -1)

        kl = F.kl_div(q.log(), p, reduction='none').sum(dim=1)

        sample_weights.append(kl + 1e-6)
        idx_ptr += num_samples

    sampling_list = max_num * torch.ones(n_cls) - torch.tensor(class_num_list, dtype=torch.float32)

    sources_per_class = []
    source_class_ids = []

    for i, (cls_idx, samp_num, weights) in enumerate(zip(idx_info, sampling_list, sample_weights)):
        if samp_num > 0 and len(cls_idx) > 0:

            num_to_gen = int(samp_num.item())
            rel_idx = torch.multinomial(weights, num_to_gen, replacement=True)
            sources_per_class.append(cls_idx[rel_idx.cpu()])
            source_class_ids.append(i)

    if not sources_per_class:
        return torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long), ema_probs

    weight_vectors = torch.ones((n_cls, n_cls), device=device)
    weight_vectors.fill_diagonal_(confidence_mix_weight)
    base_level_prob = torch.mul(ema_probs, weight_vectors)

    dst_idx_all = []
    temp_idx_info = torch.cat(idx_info)

    for src_nodes, src_cls_id in zip(sources_per_class, source_class_ids):
        num_to_sample = len(src_nodes)
        current_level_prob = base_level_prob[src_cls_id]
        class_level_prob = F.softmax(current_level_prob / temperature, dim=0)
        prob_node_level = class_level_prob.repeat_interleave(new_class_num_list)

        dst_idx_local = torch.multinomial(prob_node_level + 1e-12, num_to_sample, True)
        dst_idx_all.append(temp_idx_info[dst_idx_local.cpu()])

    sampling_src_idx = torch.cat(sources_per_class)
    sampling_dst_idx = torch.cat(dst_idx_all)

    sampling_src_idx, sorted_idx = torch.sort(sampling_src_idx)
    sampling_dst_idx = sampling_dst_idx[sorted_idx]

    return sampling_src_idx, sampling_dst_idx, ema_probs



