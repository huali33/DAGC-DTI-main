import os
import torch
import numpy as np
import scipy.sparse as sp
import pickle
from torch_geometric.data import Data
from DAGC.args import TrainArgs
from .graphcl_pretrain import pretrain_graphcl_for_similarity_graphs


def pre_train(save_dir):
    """GraphCL + Alignment 自监督预训练（无 DTI 数据）"""
    print(f"[INFO] 使用 GraphCL + Alignment 进行无监督预训练（不使用 DTI 矩阵）")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = TrainArgs().parse_args()
    path = os.path.abspath(args.data_path.rsplit('/', 1)[0])
    save_dir = os.path.abspath(save_dir)
    print(f"[INFO] 相似矩阵路径: {path}")

    dd_path = os.path.join(path, "matrix_d_d.txt")
    pp_path = os.path.join(path, "matrix_p_p.txt")
    print(f"[DEBUG] DDI 路径: {dd_path}")
    print(f"[DEBUG] PPI 路径: {pp_path}")

    for p in [dd_path, pp_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"[ERROR] 未找到必要文件: {p}")

    numpy_dd = np.loadtxt(dd_path, dtype=int, delimiter=' ')
    print(f"[DEBUG] 加载 DDI 矩阵成功，形状={numpy_dd.shape}")
    edge_index_temp_dd = sp.coo_matrix(numpy_dd)
    indices_dd = np.vstack((edge_index_temp_dd.row, edge_index_temp_dd.col))
    data_dd = Data(
        x=torch.rand(numpy_dd.shape[0], 167),
        edge_index=torch.LongTensor(indices_dd)
    )

    numpy_pp = np.loadtxt(pp_path, dtype=int, delimiter=' ')
    print(f"[DEBUG] 加载 PPI 矩阵成功，形状={numpy_pp.shape}")
    edge_index_temp_pp = sp.coo_matrix(numpy_pp)
    indices_pp = np.vstack((edge_index_temp_pp.row, edge_index_temp_pp.col))
    data_pp = Data(
        x=torch.rand(numpy_pp.shape[0], 256),
        edge_index=torch.LongTensor(indices_pp)
    )

    loss_cfg = {
        "contrast_weight": 1.0,      # NT-Xent
        "consistency_weight": 0.10,  # Structure consistency
        "align_weight": 0.25,        # Graph alignment
    }
    loss_history = []

    drug_rep, pro_rep = pretrain_graphcl_for_similarity_graphs(
        data_dd=data_dd,
        data_pp=data_pp,
        epochs=1500,
        print_every=100,
        lr=2e-4,
        tau=0.2,
        save_dir=save_dir,
        loss_cfg=loss_cfg,
        history_buffer=loss_history
    )
    drug_rep = torch.nan_to_num(drug_rep, nan=0.0, posinf=0.0, neginf=0.0)
    pro_rep = torch.nan_to_num(pro_rep, nan=0.0, posinf=0.0, neginf=0.0)

    if loss_history:
        last_entry = loss_history[-1]
        weights = last_entry.get("weights", {})
        print(f"[INFO] Final loss weights → contrast={weights.get('contrast', 0):.3f}, "
              f"consistency={weights.get('consistency', 0):.3f}, "
              f"align={loss_cfg.get('align_weight', 0):.3f}")

    print(f"[INFO] GraphCL 无监督预训练完成，保存至 {save_dir}")
    print(f"[INFO] 药物节点维度: {drug_rep.shape}, 蛋白节点维度: {pro_rep.shape}")

    mapping = {
        "num_drugs": data_dd.num_nodes,
        "num_proteins": data_pp.num_nodes,
        "drug_indices": list(range(data_dd.num_nodes)),
        "protein_indices": list(range(data_pp.num_nodes))
    }
    mapping_path = os.path.join(save_dir, "graphcl_mapping.pkl")
    with open(mapping_path, "wb") as f:
        pickle.dump(mapping, f)
    print(f"[INFO] 已保存 GraphCL 映射文件 → {mapping_path}")

    dataset_copy = os.path.join(path, "graphcl_mapping.pkl")
    try:
        import shutil
        shutil.copy(mapping_path, dataset_copy)
        print(f"[INFO] 已复制 GraphCL 映射到数据集目录 → {dataset_copy}")
    except Exception as e:
        print(f"[WARN] 无法复制映射文件: {e}")

    return drug_rep.to(device), pro_rep.to(device)
