import os.path as osp
import tqdm
import random
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from balance_softmax import BalancedSoftmax


from args import parse_args
from class_prototype import get_confidence, APPNP_Embedding, compute_class_features
from cluster import get_clustered_centers, predict_with_multiple_prototypes

from data_utils import get_dataset, get_idx_info, make_longtailed_data_remove, get_step_split, split_for_Amazon_natural_LT
from gens import duplicate_neighbor, saliency_mixup, sampling_idx_individual_dst, neighbor_sampling, sampling_idx_kl_ema
from nets import create_gcn, create_gat, create_sage
from utils import CrossEntropy
from sklearn.metrics import balanced_accuracy_score, f1_score
from neighbor_dist import get_PPR_adj, get_heat_adj, get_ins_neighbor_dist

import warnings
warnings.filterwarnings("ignore")

def train():
    global class_num_list, idx_info, prev_out,node_index,ema_avg_conf
    global data_train_mask, data_val_mask, data_test_mask,data_unlabeled_mask,Diffusion,pred
    model.train()
    optimizer.zero_grad()
    if epoch > args.warmup:

        # identifying source samples
        prev_out_local = prev_out[train_idx]

        #EMA越大 越依赖当前轮次预测
        sampling_src_idx, sampling_dst_idx, ema_avg_conf = sampling_idx_kl_ema(class_num_list, idx_info, prev_out_local,device,
                                                                         args.max, args.target_temp,args.confidence_mix_weight,
                                                                         prev_ema_probs=ema_avg_conf,ema_alpha=0.8)

        beta = torch.distributions.beta.Beta(1, 100)
        lam = beta.sample((len(sampling_src_idx),)).unsqueeze(1)
        new_x, similar_matrix= saliency_mixup(data.x, sampling_src_idx, sampling_dst_idx, lam,
                                                                 train_node_mask)

        # semimxup
        new_edge_index = neighbor_sampling(data.x.size(0), data.edge_index[:, train_edge_mask], sampling_src_idx,
                                           sampling_dst_idx, similar_matrix, neighbor_dist_list,
                                           device, args.alpha,
                                           args.beta, node_index, data.x[train_node_mask].size(0))

    else:
        sampling_src_idx, sampling_dst_idx = sampling_idx_individual_dst(class_num_list, idx_info, device)
        beta = torch.distributions.beta.Beta(2, 2)
        lam = beta.sample((len(sampling_src_idx),)).unsqueeze(1)
        new_edge_index = duplicate_neighbor(data.x.size(0), data.edge_index[:, train_edge_mask], sampling_src_idx)
        new_x, _ = saliency_mixup(data.x, sampling_src_idx, sampling_dst_idx, lam,
                                                    train_node_mask)

    with torch.no_grad():
        output = model(new_x, new_edge_index)
        unlabeled_logits = output[:data.num_nodes]

        # if epoch > 0 and epoch % 100 == 0:
        #     x1, edge1 = graph_view_augment(new_x, new_edge_index, feat_drop_prob=0, edge_drop_prob=0)
        #     Diffusion = APPNP_Embedding(x1, edge1, k=args.T, alpha=args.realpha).to(device)[:data.num_nodes]
        #     class_center = compute_class_features(Diffusion, idx_info)
        #     unlabel_similar_matrix = similar_matrix_produce(class_center, Diffusion, device)
        #     conf, pred = get_confidence(unlabel_similar_matrix, with_softmax=False)
        #     # context_pred_label[data_train_mask] = data.y[data_train_mask]

        confidence, pred_label = get_confidence(unlabeled_logits, with_softmax=False)
        same_mask = (pred_label == pred) & data_unlabeled_mask
        pseudo_mask = same_mask
        n_cls = int(data.y.max().item() + 1)
        class_num_list_u = torch.tensor([(pred_label[pseudo_mask] == i).sum().item() for i in range(n_cls)])

    output = model(new_x, new_edge_index)
    prev_out = output
    add_num = output.shape[0] - data_train_mask.shape[0]
    new_train_mask = torch.ones(add_num, dtype=torch.bool, device=data.x.device)
    new_train_mask = torch.cat((data_train_mask, new_train_mask), dim=0)
    _new_y = data.y[sampling_src_idx].clone()
    new_y = torch.cat((data.y[data_train_mask], _new_y), dim=0)
    loss = criterion(output[new_train_mask], new_y)

    if epoch > args.finetune_warmup:

        loss = loss + criterion_fine(output[:data.num_nodes][pseudo_mask], pred_label[pseudo_mask],class_num_list_u)* args.finetune_scale

    loss.backward()

    with torch.no_grad():
        model.eval()
        output = model(data.x, data.edge_index[:,train_edge_mask])
        val_loss= F.cross_entropy(output[data_val_mask], data.y[data_val_mask])
    optimizer.step()
    scheduler.step(val_loss)
    return

@torch.no_grad()
def test():
    model.eval()
    logits = model(data.x, data.edge_index[:,train_edge_mask])
    accs, baccs, f1s = [], [], []
    for mask in [data_train_mask, data_val_mask, data_test_mask]:
        pred = logits[mask].max(1)[1]
        y_pred = pred.cpu().numpy()
        y_true = data.y[mask].cpu().numpy()
        acc = pred.eq(data.y[mask]).sum().item() / mask.sum().item()
        bacc = balanced_accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro')
        accs.append(acc)
        baccs.append(bacc)
        f1s.append(f1)
    return accs, baccs, f1s


args = parse_args()
seed = args.seed
device = torch.device(args.device)

torch.cuda.empty_cache()
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(seed)
np.random.seed(seed)
path = args.data_path

path = osp.join(path, args.dataset)
dataset = get_dataset(args.dataset, path, split_type='full')
data = dataset[0]
n_cls = data.y.max().item() + 1
data = data.to(device)

if args.dataset in ['Cora', 'CiteSeer', 'PubMed']:
    data_train_mask, data_val_mask, data_test_mask = data.train_mask.clone(), data.val_mask.clone(), data.test_mask.clone()
    stats = data.y[data_train_mask]
    n_data = []
    for i in range(n_cls):
        data_num = (stats == i).sum()
        n_data.append(int(data_num.item()))
    idx_info = get_idx_info(data.y, n_cls, data_train_mask)
    class_num_list, data_train_mask, idx_info, train_node_mask, train_edge_mask = \
        make_longtailed_data_remove(data.edge_index, data.y, n_data, n_cls, args.imb_ratio, data_train_mask.clone())
    train_idx = data_train_mask.nonzero().squeeze()

    labels_local = data.y.view([-1])[train_idx]
    train_idx_list = train_idx.cpu().tolist()
    local2global = {i: train_idx_list[i] for i in range(len(train_idx_list))}
    global2local = dict([val, key] for key, val in local2global.items())
    idx_info_list = [item.cpu().tolist() for item in idx_info]
    idx_info_local = [torch.tensor(list(map(global2local.get, cls_idx))) for cls_idx in idx_info_list]

elif args.dataset in ['Amazon-Computers', 'Amazon-Photo','Coauthor-CS']:
    print(args.dataset)
    data_train_mask, data_val_mask, data_test_mask = split_for_Amazon_natural_LT(data.y.clone(), n_cls,
                                                                                     args.imb_ratio)

    stats = data.y[data_train_mask]
    n_data = []
    for i in range(n_cls):
        data_num = (stats == i).sum()
        n_data.append(int(data_num.item()))
    idx_info = get_idx_info(data.y, n_cls, data_train_mask)
    class_num_list, data_train_mask, idx_info, train_node_mask, train_edge_mask = \
         make_longtailed_data_remove(data.edge_index, data.y, n_data, n_cls, 1, data_train_mask.clone())
    train_idx = data_train_mask.nonzero().squeeze()

    labels_local = data.y.view([-1])[train_idx]
    train_idx_list = train_idx.cpu().tolist()
    local2global = {i: train_idx_list[i] for i in range(len(train_idx_list))}
    global2local = dict([val, key] for key, val in local2global.items())
    idx_info_list = [item.cpu().tolist() for item in idx_info]
    idx_info_local = [torch.tensor(list(map(global2local.get, cls_idx))) for cls_idx in idx_info_list]

else:
    raise NotImplementedError

labels_local = data.y.view([-1])[train_idx]
train_idx_list = train_idx.cpu().tolist()
local2global = {i: train_idx_list[i] for i in range(len(train_idx_list))}
global2local = dict([val, key] for key, val in local2global.items())
idx_info_list = [item.cpu().tolist() for item in idx_info]
idx_info_local = [torch.tensor(list(map(global2local.get, cls_idx))) for cls_idx in idx_info_list]
if args.gdc == 'ppr':
    neighbor_dist_list, adj = get_PPR_adj(data.x, data.edge_index[:, train_edge_mask], alpha=0.05, k=128, eps=None)
elif args.gdc == 'hk':
    neighbor_dist_list, adj = get_heat_adj(data.x, data.edge_index[:, train_edge_mask], t=5.0, k=None, eps=0.0001)
elif args.gdc == 'none':
    neighbor_dist_list = get_ins_neighbor_dist(data.y.size(0), data.edge_index[:, train_edge_mask], data_train_mask,
                                                   device)
if args.net == 'GCN':
    model = create_gcn(nfeat=dataset.num_features, nhid=args.feat_dim, nclass=n_cls, dropout=args.dropout,
                           nlayer=args.n_layer)
elif args.net == 'GAT':
    model = create_gat(nfeat=dataset.num_features, nhid=args.feat_dim, nclass=n_cls, dropout=args.dropout,
                           nlayer=args.n_layer)
elif args.net == "SAGE":
    model = create_sage(nfeat=dataset.num_features, nhid=args.feat_dim, nclass=n_cls, dropout=args.dropout,
                            nlayer=args.n_layer)
else:
    raise NotImplementedError("Not Implemented Architecture!")
model = model.to(device)
criterion = CrossEntropy().to(device)
criterion_fine = BalancedSoftmax().to(device)

optimizer = torch.optim.Adam(
        [dict(params=model.reg_params, weight_decay=5e-4), dict(params=model.non_reg_params, weight_decay=0), ],
        lr=args.lr)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=100,
                                                           verbose=False)

node_index = torch.arange(data.x.size(0)).to(device)
node_index = node_index[train_node_mask]

best_val_acc_f1 = 0
saliency, prev_out = None, None

print(class_num_list)

ema_avg_conf = None

device = args.device
data.x = data.x.to(device)
data.edge_index = data.edge_index.to(device)
Diffusion = APPNP_Embedding(data.x, data.edge_index[:, train_edge_mask], k=args.T, alpha=args.realpha).to(device)

# data_unlabeled_mask = data_test_mask
data_unlabeled_mask = data_val_mask

# # 均值中心
# class_center = compute_class_features(Diffusion, idx_info)
# unlabel_similar_matrix = similar_matrix_produce(class_center, Diffusion, device)
# conf, pred = get_confidence(unlabel_similar_matrix, with_softmax=False)

# 聚类中心
cluster_centers, center_labels = get_clustered_centers(
        Diffusion,
        data.y,
        data_train_mask,
        num_prototypes=3,
        normalize=True
    )

conf, pred = predict_with_multiple_prototypes(
        Diffusion,
        cluster_centers,
        center_labels
    )

for epoch in tqdm.tqdm(range(args.epoch)):
    train()
    accs, baccs, f1s = test()
    train_acc, val_acc, tmp_test_acc = accs
    train_f1, val_f1, tmp_test_f1 = f1s
    val_acc_f1 = val_f1
    if val_acc_f1 > best_val_acc_f1:
        best_val_acc_f1 = val_acc_f1
        test_acc = accs[2]
        test_bacc = baccs[2]
        test_f1 = f1s[2]

test_acc = test_acc * 100
test_bacc = test_bacc * 100
test_f1 = test_f1 * 100

print('acc: {:.2f}, bacc: {:.2f}, f1: {:.2f},best_val_acc: {:.2f}'.format(test_acc, test_bacc,test_f1 , best_val_acc_f1 * 100))