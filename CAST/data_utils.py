import torch
import numpy as np
from torch_scatter import scatter_add
def get_dataset(name, path, split_type='public'):
    import torch_geometric.transforms as T

    if name == "Cora" or name == "CiteSeer" or name == "PubMed":
        from torch_geometric.datasets import Planetoid
        dataset = Planetoid(path, name, transform=T.NormalizeFeatures(), split=split_type)
    elif name == 'Amazon-Computers':
        from torch_geometric.datasets import Amazon
        return Amazon(root=path, name='computers', transform=T.NormalizeFeatures())
    elif name == 'Amazon-Photo':
        from torch_geometric.datasets import Amazon
        return Amazon(root=path, name='photo', transform=T.NormalizeFeatures())
    elif name == 'Coauthor-CS':
        from torch_geometric.datasets import Coauthor
        return Coauthor(root=path, name='cs', transform=T.NormalizeFeatures())
    else:
        raise NotImplementedError("Not Implemented Dataset!")

    return dataset

def get_idx_info(label, n_cls, train_mask):
    index_list = torch.arange(len(label))
    index_list =index_list.to(train_mask.device)
    idx_info = []
    for i in range(n_cls):
        cls_indices = index_list[((label == i) & train_mask)]
        idx_info.append(cls_indices)
    return idx_info

def make_longtailed_data_remove(edge_index, label, n_data, n_cls, ratio, train_mask):
    # Sort from major to minor
    n_data = torch.tensor(n_data)
    sorted_n_data, indices = torch.sort(n_data, descending=True)
    inv_indices = np.zeros(n_cls, dtype=np.int64)
    for i in range(n_cls):
        inv_indices[indices[i].item()] = i##每一类标签数的排名
    assert (torch.arange(len(n_data))[indices][torch.tensor(inv_indices)] - torch.arange(len(n_data))).sum().abs() < 1e-12

    # Compute the number of nodes for each class following LT rules
    mu = np.power(1/ratio, 1/(n_cls - 1))
    n_round = []
    class_num_list = []
    for i in range(n_cls):
        assert int(sorted_n_data[0].item() * np.power(mu, i)) >= 1
        class_num_list.append(int(min(sorted_n_data[0].item() * np.power(mu, i), sorted_n_data[i])))
        """
        Note that we remove low degree nodes sequentially (10 steps)
        since degrees of remaining nodes are changed when some nodes are removed
        """
        if i < 1: # We does not remove any nodes of the most frequent class
            n_round.append(1)
        else:
            n_round.append(10)
    class_num_list = np.array(class_num_list)
    class_num_list = class_num_list[inv_indices]
    n_round = np.array(n_round)[inv_indices]

    # Compute the number of nodes which would be removed for each class
    remove_class_num_list = [n_data[i].item()-class_num_list[i] for i in range(n_cls)]
    remove_idx_list = [[] for _ in range(n_cls)]
    cls_idx_list = []
    index_list = torch.arange(len(train_mask))
    index_list = index_list.to(edge_index.device)
    original_mask = train_mask.clone()
    for i in range(n_cls):
        cls_idx_list.append(index_list[(label == i) & original_mask])

    for i in indices.numpy():
        for r in range(1,n_round[i]+1):
            # Find removed nodes
            node_mask = label.new_ones(label.size(), dtype=torch.bool)
            node_mask[sum(remove_idx_list,[])] = False

            # Remove connection with removed nodes
            row, col = edge_index[0], edge_index[1]
            row_mask = node_mask[row]
            col_mask = node_mask[col]
            edge_mask = row_mask & col_mask

            # Compute degree
            degree = scatter_add(torch.ones_like(col[edge_mask]), col[edge_mask], dim_size=label.size(0)).to(row.device)
            degree = degree[cls_idx_list[i]]

            # Remove nodes with low degree first (number increases as round increases)
            # Accumulation does not be problem since
            _, remove_idx = torch.topk(degree, (r*remove_class_num_list[i])//n_round[i], largest=False)
            remove_idx = cls_idx_list[i][remove_idx]
            remove_idx = remove_idx.cpu()
            remove_idx_list[i] = list(remove_idx.numpy())

    # Find removed nodes
    node_mask = label.new_ones(label.size(), dtype=torch.bool)
    node_mask[sum(remove_idx_list,[])] = False

    # Remove connection with removed nodes
    row, col = edge_index[0], edge_index[1]
    row_mask = node_mask[row]
    col_mask = node_mask[col]
    edge_mask = row_mask & col_mask

    train_mask = node_mask & train_mask
    idx_info = []
    for i in range(n_cls):
        cls_indices = index_list[(label == i) & train_mask]
        idx_info.append(cls_indices)

    return list(class_num_list), train_mask, idx_info, node_mask, edge_mask

def get_step_split(imb_ratio, valid_each, labeling_ratio, all_idx, all_label, nclass):
    base_valid_each = valid_each

    head_list = [i for i in range(nclass//2)] 

    all_class_list = [i for i in range(nclass)]
    tail_list = list(set(all_class_list) - set(head_list))

    h_num = len(head_list)
    t_num = len(tail_list)

    base_train_each = int( len(all_idx) * labeling_ratio / (t_num + h_num * imb_ratio) )

    idx2train,idx2valid = {},{}

    total_train_size = 0
    total_valid_size = 0

    for i_h in head_list: 
        idx2train[i_h] = int(base_train_each * imb_ratio)
        idx2valid[i_h] = int(base_valid_each * 1) 

        total_train_size += idx2train[i_h]
        total_valid_size += idx2valid[i_h]

    for i_t in tail_list: 
        idx2train[i_t] = int(base_train_each * 1)
        idx2valid[i_t] = int(base_valid_each * 1)

        total_train_size += idx2train[i_t]
        total_valid_size += idx2valid[i_t]

    train_list = [0 for _ in range(nclass)]
    train_node = [[] for _ in range(nclass)]
    train_idx  = []

    for iter1 in all_idx:
        iter_label = all_label[iter1]
        if train_list[iter_label] < idx2train[iter_label]:
            train_list[iter_label]+=1
            train_node[iter_label].append(iter1)
            train_idx.append(iter1)

        if sum(train_list)==total_train_size:break

    assert sum(train_list)==total_train_size

    after_train_idx = list(set(all_idx)-set(train_idx))

    valid_list = [0 for _ in range(nclass)]
    valid_idx  = []
    for iter2 in after_train_idx:
        iter_label = all_label[iter2]
        if valid_list[iter_label] < idx2valid[iter_label]:
            valid_list[iter_label]+=1
            valid_idx.append(iter2)
        if sum(valid_list)==total_valid_size:break

    test_idx = list(set(after_train_idx)-set(valid_idx))

    return train_idx, valid_idx, test_idx, train_node


from sklearn.model_selection import train_test_split
def split_for_Amazon_natural_LT(labels, num_class: int, ratio: float):
    training_ratio = 10. / 100.
    validation_ratio = 10. / (100. - 10.)
    num_nodes = labels.size(0)
    labels_cpu = labels.cpu()
    labels_np = labels.cpu().numpy()

    data_train_mask = torch.zeros(num_nodes).bool()
    valid_test_nids = []
    index = torch.arange(num_nodes)

    class_index_list = []
    class_num_list = []
    for i in range(num_class):
        class_index_list.append(index[labels_cpu == i])
        class_num_list.append((labels_cpu == i).sum().item())

    class_num_tensor = torch.tensor(class_num_list)
    sorted_n_data, sorted_indices = torch.sort(class_num_tensor, descending=True)

    mu = np.power(1. / ratio, 1. / (num_class - 1.))
    mu_list = []
    for i in range(num_class):
        mu_list.append(np.power(mu, i))
    mu_array = np.array(mu_list)
    mu_array = mu_array / np.sum(mu_array)

    torch.manual_seed(0)
    for i in range(num_class):
        total_num_per_class = sorted_n_data[i].item()
        num_train_per_class = int(np.ceil(num_nodes * training_ratio * mu_array[i]))

        org_index = sorted_indices[i].item()
        index_perm = torch.randperm(total_num_per_class)
        tmp_train_index = class_index_list[org_index][index_perm][:num_train_per_class]
        tmp_val_test_index = class_index_list[org_index][index_perm][num_train_per_class:]

        data_train_mask[tmp_train_index] = True
        valid_test_nids.append(tmp_val_test_index)
    valid_test_nids = torch.cat(valid_test_nids, dim=0).numpy()

    valid_idx, test_idx = train_test_split(valid_test_nids, stratify=labels_np[valid_test_nids],
                                           train_size=validation_ratio, random_state=2,
                                           shuffle=True)

    data_train_mask = data_train_mask.to(labels.device)
    data_valid_mask = torch.zeros(num_nodes, dtype=torch.bool).to(labels.device)
    data_test_mask = torch.zeros(num_nodes, dtype=torch.bool).to(labels.device)

    data_valid_mask[torch.tensor(valid_idx).long()] = True
    data_test_mask[torch.tensor(test_idx).long()] = True

    return data_train_mask, data_valid_mask, data_test_mask


