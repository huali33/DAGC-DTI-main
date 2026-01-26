import os
from typing import List, Union, Tuple
import numpy as np
from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool
from DAGC.args import TrainArgs
from DAGC.features import BatchMolGraph
from DAGC.features.featurization import get_atom_fdim
from DAGC.nn_utils import initialize_weights

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# python train.py --data_path ./dataset/biosnap.csv --metric auc --dataset_type classification --save_dir GCL_and_Seq_smiles_thredhold0.5 --target_columns label --epochs 150 --ensemble_size 1 --num_folds 10 --batch_size 50 --aggregation mean --dropout 0.1 --save_preds


def batchmol_to_graph(mol_batch: BatchMolGraph) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a BatchMolGraph to PyG-compatible tensors."""
    f_atoms = torch.as_tensor(mol_batch.f_atoms, dtype=torch.float32)
    f_atoms = f_atoms[1:]  # remove padding row

    a2a = torch.as_tensor(mol_batch.get_a2a(), dtype=torch.long)[1:]
    max_deg = mol_batch.max_num_bonds
    dst_nodes = torch.arange(1, mol_batch.n_atoms, dtype=torch.long)
    dst_nodes = dst_nodes.repeat_interleave(max_deg)
    neighbors = a2a.reshape(-1)
    mask = neighbors > 0
    edge_src = (neighbors[mask] - 1).long()
    edge_dst = (dst_nodes[mask] - 1).long()
    if edge_src.numel() == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.stack([edge_src, edge_dst], dim=0)

    batch_indices = []
    for idx, (_, length) in enumerate(mol_batch.a_scope):
        if length == 0:
            continue
        batch_indices.append(torch.full((length,), idx, dtype=torch.long))
    batch = torch.cat(batch_indices, dim=0) if batch_indices else torch.zeros(0, dtype=torch.long)

    return f_atoms, edge_index, batch


class MultiScaleGraphEncoder(nn.Module):
    def __init__(self, atom_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(atom_dim, hidden_dim)
        self.convs = nn.ModuleList([
            SAGEConv(hidden_dim, hidden_dim),
            SAGEConv(hidden_dim, hidden_dim),
            GATConv(hidden_dim, hidden_dim, heads=2, concat=False),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in self.convs])
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.layer_logits = nn.Parameter(torch.zeros(len(self.convs)))
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, mol_batch: BatchMolGraph, device: torch.device) -> torch.Tensor:
        x, edge_index, batch = batchmol_to_graph(mol_batch)
        if x.size(0) == 0:
            # handle empty graphs gracefully
            return torch.zeros((len(mol_batch.a_scope), self.output_proj[0].out_features), device=device)

        x = self.input_proj(x.to(device))
        edge_index = edge_index.to(device)
        batch = batch.to(device)

        outputs = []
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index)
            h_new = self.act(h_new)
            h_new = self.dropout(h_new)
            h = norm(h + h_new)
            outputs.append(global_mean_pool(h, batch))

        stacked = torch.stack(outputs, dim=1)  # [B, L, d]
        weights = torch.softmax(self.layer_logits, dim=0)
        fused = torch.einsum('l,bld->bd', weights, stacked)
        return self.output_proj(fused)


class MultiScaleSequenceEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, kernel_sizes: Tuple[int, ...] = (3, 5, 7), dropout: float = 0.1):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, hidden_dim, kernel_size=ks, padding=ks // 2),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU()
            ) for ks in kernel_sizes
        ])
        self.branch_logits = nn.Parameter(torch.zeros(len(kernel_sizes)))
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, seq_tensor: torch.Tensor) -> torch.Tensor:
        pooled = []
        for branch in self.branches:
            h = branch(seq_tensor)
            max_p = F.adaptive_max_pool1d(h, 1).squeeze(-1)
            avg_p = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
            pooled.append(torch.cat([max_p, avg_p], dim=1))
        stacked = torch.stack(pooled, dim=1)  # [B, L, 2*hidden]
        weights = torch.softmax(self.branch_logits, dim=0)
        fused = torch.einsum('l,bld->bd', weights, stacked)
        return self.proj(self.dropout(fused))


class InteractionModel(nn.Module):

    def __init__(self, args: TrainArgs, featurizer: bool = False):

        super(InteractionModel, self).__init__()

        self.classification = args.dataset_type == 'classification'
        self.multiclass = args.dataset_type == 'multiclass'
        self.featurizer = featurizer

        self.embedding_xt = nn.Embedding(args.vocab_size, args.prot_hidden*2)

        atom_dim = get_atom_fdim(overwrite_default_atom=args.overwrite_default_atom_features)
        self.graph_encoder = MultiScaleGraphEncoder(atom_dim, args.hidden_size, dropout=args.dropout)
        self.sequence_encoder = MultiScaleSequenceEncoder(
            in_channels=args.prot_hidden * 2,
            hidden_dim=args.hidden_size,
            kernel_sizes=(3, 5, 7),
            dropout=args.dropout
        )

        self.align_loss = None
        self.cross_loss = None

        fusion_dim = 2 * args.hidden_size + 2 * args.graphcl_dim
        self.fc1 = nn.Linear(fusion_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 1)
        self.d1 = nn.Dropout(p=0.1)
        self.d2 = nn.Dropout(p=0.1)
        self.d3 = nn.Dropout(p=0.1)
        self.leaky = nn.LeakyReLU()
        self.output_size = args.num_tasks
        if self.multiclass:
            self.output_size *= args.multiclass_num_classes

        if self.classification:
            self.sigmoid = nn.Sigmoid()

        if self.multiclass:
            self.multiclass_softmax = nn.Softmax(dim=2)

        initialize_weights(self)

    def fingerprint(self,
                    batch: Union[List[List[str]], List[List[Chem.Mol]], List[List[Tuple[Chem.Mol, Chem.Mol]]], List[
                        BatchMolGraph]],
                    features_batch: List[np.ndarray] = None,
                    atom_descriptors_batch: List[np.ndarray] = None) -> torch.FloatTensor:
        device = next(self.parameters()).device
        mol_batch = batch[0] if isinstance(batch, list) else batch
        return self.graph_encoder(mol_batch, device)

    def forward(self,
                batch: Union[
                    List[List[str]], List[List[Chem.Mol]], List[List[Tuple[Chem.Mol, Chem.Mol]]], List[BatchMolGraph]],
                kmer_tensor: torch.Tensor = None,
                smiles_tensor: torch.Tensor = None,
                sequence_tensor: List[np.ndarray] = None,
                drug_rep: torch.Tensor = None,
                pro_rep: torch.Tensor = None
                ):

        device = next(self.parameters()).device
        sequence_tensor = sequence_tensor.to(device)
        embedded_xt = self.embedding_xt(sequence_tensor).permute(0, 2, 1)
        seq = self.sequence_encoder(embedded_xt)

        mol_batch = batch[0] if isinstance(batch, list) else batch
        drug = self.graph_encoder(mol_batch, device)

        drug_rep = drug_rep.to(device)
        pro_rep = pro_rep.to(device)

        pair = torch.cat((drug, drug_rep, pro_rep, seq), dim=1)
        self.cross_loss = None

        f1 = self.d2(self.leaky(self.fc1(self.d1(pair))))
        f2 = self.d3(self.leaky(self.fc2(f1)))
        f3 = self.leaky(self.fc3(f2))
        output = self.fc4(f3)

        self.align_loss = None

        return output
