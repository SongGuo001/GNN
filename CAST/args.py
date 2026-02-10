import argparse
import torch
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--device', type=str, default='cuda:1', help='device')
    parser.add_argument('--seed', type=int, default=100, help='seed')
    parser.add_argument('--dataset', type=str, choices=['Cora', 'CiteSeer', 'PubMed', 'Amazon-Photo', 'Amazon-Computers'], default='Cora', help='dataset name')
    parser.add_argument('--data_path', type=str, default='datasets/', help='data path')
    parser.add_argument('--imb_ratio', type=float, default=100, help='imbalance ratio')
    parser.add_argument('--net', type=str, choices=['GCN', 'GAT', 'SAGE'], default='GCN', help='GNN bachbone')
    parser.add_argument('--n_layer', type=int, default=2, help='the number of layers')
    parser.add_argument('--feat_dim', type=int, default=256, help='feature dimension')
    parser.add_argument('--warmup', type=int, default=5, help='warmup epoch')
    parser.add_argument('--epoch', type=int, default=1500, help='epoch')
    parser.add_argument('--lr', type=float, default=0.02, help='learning rate')
    parser.add_argument('--tau', type=int, default=2, help='temperature in the softmax function when calculating confidence-based node hardness')
    parser.add_argument('--no_mask', action="store_true", help='whether to mask the self class in sampling neighbor classes. default is mask')
    parser.add_argument('--gdc', type=str, choices=['ppr', 'hk', 'none'], default='ppr', help='how to convert to weighted graph')
    parser.add_argument('--dropout', type=float, default=0.5, help='this is dropout parameter')

    parser.add_argument('--confidence_mix_weight', type=float, default=0.8, help='Confidence_mix_weight  for the target sampling distribution')
    parser.add_argument('--target_temp', type=float, default=2,help='Temperature for sharpening the target sampling distribution.')
    parser.add_argument('--max', default=False, help='synthesizing to max or mean num of training set. default is mean')
    parser.add_argument('--T', type=int, default=20, help='Propagation step')
    parser.add_argument('--realpha', type=float, default=0.10, help='restart probability')
    parser.add_argument('--finetune_warmup', type=int, default=5,help='Epoch to start pseudo-label finetuning')
    parser.add_argument('--finetune_scale', type=float, default=1,help='The scaling ratio for pseudo-label finetuning loss')

    args = parser.parse_args()
    return args
