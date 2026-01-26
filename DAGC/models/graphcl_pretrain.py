# DAGC/models/graphcl_pretrain.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import dropout_edge, coalesce
import numpy as np
from typing import Optional

# ========== Utils: Graph Augmentations (node-aligned) ==========
@torch.no_grad()
def aug_edge_dropout(data: Data, drop_p: float):
    ei, _ = dropout_edge(data.edge_index, p=drop_p, force_undirected=True)
    ei = coalesce(ei)
    return Data(x=data.x, edge_index=ei)

@torch.no_grad()
def aug_attr_mask(data: Data, mask_p: float):
    x = data.x.clone()
    if mask_p > 0:
        x[torch.rand_like(x) < mask_p] = 0.0
    return Data(x=x, edge_index=data.edge_index)

@torch.no_grad()
def aug_attr_shift(data: Data, shift_p: float, noise_std: float = 0.1):
    x = data.x.clone()
    if shift_p > 0:
        mask = (torch.rand(x.shape[1], device=x.device) < shift_p)
        if mask.any():
            x[:, mask] += torch.randn_like(x[:, mask]) * noise_std
    return Data(x=x, edge_index=data.edge_index)

@torch.no_grad()
def aug_pipeline(data: Data, edge_drop_p=0.1, feat_mask_p=0.1, feat_shift_p=0.05):
    out = aug_edge_dropout(data, edge_drop_p)
    out = aug_attr_mask(out, feat_mask_p)
    out = aug_attr_shift(out, feat_shift_p)
    return out


class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hid_dim=256, out_dim=300, num_layers=2, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hid_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList([
            GCNConv(dims[i], dims[i + 1], cached=False, normalize=True)
            for i in range(len(dims) - 1)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(dims[i + 1]) for i in range(len(dims) - 2)])
        self.act = nn.PReLU()
        self.dropout = dropout

    def forward(self, x, edge_index):
        L = len(self.convs)
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != L - 1:
                x = self.bns[i](x)
                x = self.act(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class Projector(nn.Module):
    def __init__(self, in_dim, proj_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=True)
        )
    def forward(self, z):
        return self.net(z)


# ========== Losses ==========
def nt_xent_node(z1, z2, tau=0.2):
    """节点级 NT-Xent（同索引为正样本，其余为负）"""
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    sim = torch.mm(z1, z2.t()) / tau                      # [N, N]
    pos = torch.diag(sim)
    loss_i = -torch.log(torch.exp(pos) / torch.exp(sim).sum(dim=1))
    loss_j = -torch.log(torch.exp(pos) / torch.exp(sim).sum(dim=0))
    return 0.5 * (loss_i.mean() + loss_j.mean())


def consistency_loss(z1, z2):
    """两视图结构一致性：相似矩阵保持一致"""
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    s1 = z1 @ z1.t()
    s2 = z2 @ z2.t()
    return F.mse_loss(s1, s2)


def weighted_nt_xent(z1, z2, tau, weights):
    """节点加权 NT-Xent，用于调节不同节点的重要性。"""
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    sim = torch.mm(z1, z2.t()) / tau
    pos = torch.diag(sim)
    logsum_i = torch.logsumexp(sim, dim=1)
    logsum_j = torch.logsumexp(sim, dim=0)
    loss_i = -pos + logsum_i
    loss_j = -pos + logsum_j
    norm_w = weights / (weights.sum() + 1e-12)
    return 0.5 * ((norm_w * loss_i).sum() + (norm_w * loss_j).sum())


# ========== Trainer ==========
class GraphCLTrainer:
    def __init__(
        self,
        in_dim,
        hid=256,
        out=300,
        proj=256,
        lr=1e-3,
        tau=0.2,
        device="cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.encoder = GCNEncoder(in_dim, hid_dim=hid, out_dim=out, num_layers=2, dropout=0.1).to(self.device)
        self.projector = Projector(out, proj_dim=proj).to(self.device)
        self.optimizer = AdamW(
            list(self.encoder.parameters()) + list(self.projector.parameters()),
            lr=lr,
            weight_decay=1e-5
        )
        self.tau = tau

    def step(
        self,
        data: Data,
        aug_cfg_a: dict,
        aug_cfg_b: dict,
        node_weights: torch.Tensor,
        contrast_weight: float,
        consistency_weight: float
    ):
        device = self.device
        self.encoder.train()
        self.projector.train()

        data_device = Data(x=data.x.to(device), edge_index=data.edge_index.to(device))
        v1 = aug_pipeline(data_device, **aug_cfg_a)
        v2 = aug_pipeline(data_device, **aug_cfg_b)
        for v in (v1, v2):
            v.x = v.x.to(device)
            v.edge_index = v.edge_index.to(device)

        z1 = self.encoder(v1.x, v1.edge_index)
        z2 = self.encoder(v2.x, v2.edge_index)
        p1 = self.projector(z1)
        p2 = self.projector(z2)

        loss_ntx = p1.new_zeros(())
        if contrast_weight > 0:
            loss_ntx = contrast_weight * weighted_nt_xent(p1, p2, self.tau, node_weights.to(device))

        loss_cons = p1.new_zeros(())
        if consistency_weight > 0:
            loss_cons = consistency_weight * consistency_loss(p1, p2)

        total_loss = loss_ntx + loss_cons
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            "total": total_loss.item(),
            "ntx": loss_ntx.item() if contrast_weight > 0 else 0.0,
            "cons": loss_cons.item() if consistency_weight > 0 else 0.0,
        }

    @torch.no_grad()
    def encode(self, data: Data):
        self.encoder.eval()
        data = Data(x=data.x.to(self.device), edge_index=data.edge_index.to(self.device))
        z = self.encoder(data.x, data.edge_index)
        return F.normalize(z.detach(), dim=-1).to(self.device)


# ========== Main Pretrain ==========
def pretrain_graphcl_for_similarity_graphs(
    data_dd: Data,
    data_pp: Data,
    epochs=1000,
    print_every=50,
    lr=1e-3,
    tau=0.2,
    save_dir="./ckpts_graphcl",
    align_weight=0.25,
    seed: int = 42,
    loss_cfg: Optional[dict] = None,
    history_buffer: Optional[list] = None
):
    """
    GraphCL + dual similarity graph alignment (self-supervised, no DTI matrix).
    """
    from torch_geometric.utils import add_self_loops, degree, k_hop_subgraph

    def clone_with_self_loops(data: Data):
        edge_index, _ = add_self_loops(data.edge_index, num_nodes=data.num_nodes)
        # 使用 coalesce 防止重复自环带来冗余计算
        return Data(x=data.x.clone(), edge_index=coalesce(edge_index))

    def calc_graph_stats(data: Data):
        deg = degree(data.edge_index[0], num_nodes=data.num_nodes)
        num_edges = data.edge_index.size(1)
        density = num_edges / max(data.num_nodes * max(data.num_nodes - 1, 1), 1)
        return {
            "deg": deg,
            "avg_deg": deg.mean().item(),
            "max_deg": deg.max().item(),
            "zero_deg": int((deg == 0).sum().item()),
            "density": density
        }

    def adapt_augmentation(avg_deg: float):
        if avg_deg < 5:
            base = dict(edge_drop_p=0.0, feat_mask_p=0.05, feat_shift_p=0.02)
        elif avg_deg < 20:
            base = dict(edge_drop_p=0.02, feat_mask_p=0.08, feat_shift_p=0.03)
        elif avg_deg < 60:
            base = dict(edge_drop_p=0.05, feat_mask_p=0.12, feat_shift_p=0.04)
        else:
            base = dict(edge_drop_p=0.08, feat_mask_p=0.15, feat_shift_p=0.05)
        view_two = dict(
            edge_drop_p=min(base["edge_drop_p"] * 1.5 + 0.01, 0.2) if base["edge_drop_p"] > 0 else (0.02 if avg_deg >= 10 else 0.0),
            feat_mask_p=min(base["feat_mask_p"] * 1.2 + 0.02, 0.25),
            feat_shift_p=min(base["feat_shift_p"] + 0.01, 0.08)
        )
        return base, view_two

    os.makedirs(save_dir, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dd = clone_with_self_loops(data_dd)
    data_pp = clone_with_self_loops(data_pp)

    stats_dd = calc_graph_stats(data_dd)
    stats_pp = calc_graph_stats(data_pp)

    trainer_dd = GraphCLTrainer(data_dd.x.size(1), lr=lr, tau=tau, device=device)
    trainer_pp = GraphCLTrainer(data_pp.x.size(1), lr=lr, tau=tau, device=device)

    print("[INFO] Self-supervised GraphCL pretraining (no DTI edges).")
    print(f"[DEBUG] DDI nodes={data_dd.num_nodes}, edges={data_dd.edge_index.size(1)}, "
          f"avg_deg={stats_dd['avg_deg']:.2f}, zero_deg={stats_dd['zero_deg']}")
    print(f"[DEBUG] PPI nodes={data_pp.num_nodes}, edges={data_pp.edge_index.size(1)}, "
          f"avg_deg={stats_pp['avg_deg']:.2f}, zero_deg={stats_pp['zero_deg']}")

    aug_dd_view1, aug_dd_view2 = adapt_augmentation(stats_dd["avg_deg"])
    aug_pp_view1, aug_pp_view2 = adapt_augmentation(stats_pp["avg_deg"])

    cfg = loss_cfg or {}

    deg_dd = stats_dd["deg"].clamp(min=1.0)
    deg_pp = stats_pp["deg"].clamp(min=1.0)
    weight_dd = (deg_dd / deg_dd.mean()).pow(0.5)
    weight_pp = (deg_pp / deg_pp.mean()).pow(0.5)

    align_base = cfg.get("align_weight", align_weight)
    align_scale = 0.5 + 0.5 * min(stats_dd["avg_deg"], stats_pp["avg_deg"]) / (
        min(stats_dd["avg_deg"], stats_pp["avg_deg"]) + 10.0
    )
    align_coeff = align_base * align_scale

    contrast_weight = cfg.get("contrast_weight", 1.0)
    consistency_weight = cfg.get("consistency_weight", 0.1)

    for ep in range(1, epochs + 1):
        metrics_dd = trainer_dd.step(
            data_dd, aug_dd_view1, aug_dd_view2, weight_dd,
            contrast_weight=contrast_weight,
            consistency_weight=consistency_weight
        )
        metrics_pp = trainer_pp.step(
            data_pp, aug_pp_view1, aug_pp_view2, weight_pp,
            contrast_weight=contrast_weight,
            consistency_weight=consistency_weight
        )

        with torch.no_grad():
            z_d = trainer_dd.encode(data_dd)
            z_p = trainer_pp.encode(data_pp)
            align_loss = 1 - F.cosine_similarity(z_d.mean(dim=0), z_p.mean(dim=0), dim=0)
        total = (metrics_dd["total"] + metrics_pp["total"]) + align_coeff * align_loss.item()

        if ep % print_every == 0:
            print(
                f"[Epoch {ep}] "
                f"DDI: total={metrics_dd['total']:.4f}, ntx={metrics_dd['ntx']:.4f}, cons={metrics_dd['cons']:.4f} | "
                f"PPI: total={metrics_pp['total']:.4f}, ntx={metrics_pp['ntx']:.4f}, cons={metrics_pp['cons']:.4f} | "
                f"Align={align_loss.item():.4f} | Total={total:.4f}"
            )
            if history_buffer is not None:
                history_buffer.append({
                    "epoch": ep,
                    "total": float(total),
                    "align": float(align_loss.item()),
                    "ddi": metrics_dd,
                    "ppi": metrics_pp,
                    "weights": {
                        "contrast": contrast_weight,
                        "consistency": consistency_weight,
                    }
                })

    # Export artifacts
    drug_rep = trainer_dd.encode(data_dd)
    prot_rep = trainer_pp.encode(data_pp)
    torch.save(trainer_dd.encoder.state_dict(), os.path.join(save_dir, "graphcl_encoder_drug.pt"))
    torch.save(trainer_pp.encoder.state_dict(), os.path.join(save_dir, "graphcl_encoder_protein.pt"))
    torch.save(drug_rep.cpu(), os.path.join(save_dir, "drug_node_repr.pt"))
    torch.save(prot_rep.cpu(), os.path.join(save_dir, "protein_node_repr.pt"))

    print(f"[OK] Pretraining complete (no DTI edges); artefacts saved to {save_dir}")
    return drug_rep, prot_rep
