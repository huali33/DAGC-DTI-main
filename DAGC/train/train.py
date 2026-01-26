import logging
from typing import Callable
from tensorboardX import SummaryWriter
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim import lr_scheduler as _LRScheduler
from tqdm import tqdm
from DAGC.args import TrainArgs
from DAGC.data import MoleculeDataLoader
from DAGC.models import InteractionModel
import numpy as np


def train(model: InteractionModel,
          data_loader: MoleculeDataLoader,
          loss_func: Callable,
          optimizer: Optimizer,
          scheduler: _LRScheduler,
          args: TrainArgs,
          drug_rep: torch.Tensor,
          pro_rep: torch.Tensor,
          n_iter: int = 0,
          logger: logging.Logger = None,
          writer: SummaryWriter = None,
          tokenizer=None) -> int:

    debug = logger.debug if logger is not None else print

    model.train()
    loss_sum = 0.0
    iter_count = 0

    device = next(model.parameters()).device  # ✅ 模型所在设备

    skipped_index = 0
    sanitized_batches = 0

    for batch in tqdm(data_loader, total=len(data_loader), leave=False):
        # === 取本 batch 的各项 ===
        mol_batch = batch.batch_graph()             # List[BatchMolGraph]（给 MPN）
        target_batch = batch.targets()              # List[List[Optional[float]]]
        protein_sequence_batch = batch.sequences()  # List[List[str]]
        data_weights_batch = batch.data_weights()   # List[float]
        kmer = batch.three_mer()                    # (B, Lk) LongTensor（CPU）
        smiles = batch.smiles()                     # (B, Ls) LongTensor（CPU）

        # === 取索引（CPU 上拿 index，方便安全检查）===
        drug_index = batch.get_drug_index()         # LongTensor[ B ]
        pro_index = batch.get_protein_index()       # LongTensor[ B ]

        # === 索引越界检查（针对 GraphCL 预训练向量）===
        if drug_index.max().item() >= drug_rep.size(0) or pro_index.max().item() >= pro_rep.size(0) \
           or drug_index.min().item() < 0 or pro_index.min().item() < 0:
            print(
                "[WARN] 跳过该 batch：GraphCL 索引越界 | "
                f"drug_index.max()={int(drug_index.max())}/{drug_rep.size(0)}, "
                f"pro_index.max()={int(pro_index.max())}/{pro_rep.size(0)}"
            )
            skipped_index += 1
            continue  # ⛔ 直接跳过这个批次

        # === 只取当前 batch 的 GraphCL 表示，并搬到与模型相同设备 ===
        # 先在 CPU 上切片，再 .to(device) 更稳妥
        batch_drug_rep = drug_rep.index_select(0, drug_index.to(drug_rep.device))
        batch_pro_rep  = pro_rep.index_select(0, pro_index.to(pro_rep.device))

        if not torch.isfinite(batch_drug_rep).all() or not torch.isfinite(batch_pro_rep).all():
            print("[WARN] GraphCL embedding contains NaN/Inf; sanitizing current batch.")
            batch_drug_rep = torch.nan_to_num(batch_drug_rep, nan=0.0, posinf=0.0, neginf=0.0)
            batch_pro_rep = torch.nan_to_num(batch_pro_rep, nan=0.0, posinf=0.0, neginf=0.0)
            sanitized_batches += 1

        # === 目标/权重张量 ===
        mask = torch.tensor([[x is not None for x in tb] for tb in target_batch], dtype=torch.float32, device=device)
        mask_weight = torch.tensor(
            [[args.alpha if list(args.tau)[0] <= x <= list(args.tau)[1] else args.beta for x in tb]
             for tb in target_batch],
            dtype=torch.float32,
            device=device
        )
        targets = torch.tensor([[0 if x is None else x for x in tb] for tb in target_batch],
                               dtype=torch.float32, device=device)

        if args.target_weights is not None:
            target_weights = torch.tensor(args.target_weights, dtype=torch.float32, device=device)
        else:
            target_weights = torch.ones_like(targets, device=device)

        data_weights = torch.tensor(data_weights_batch, dtype=torch.float32, device=device).unsqueeze(1)

        # === 构造序列张量（保持与之前一致），模型里会自己把 sequence_tensor .to(device) ===
        dummy_array = [0] * args.sequence_length
        seq_idx_lists = [list(tokenizer.encode(list(t[0]))) + dummy_array for t in protein_sequence_batch]

        trimmed = []
        for arr in seq_idx_lists:
            while len(arr) > args.sequence_length:
                arr.pop()  # 截断到固定长度
            trimmed.append(np.zeros(args.sequence_length) + np.array(arr))

        sequence_tensor = torch.LongTensor(np.asarray(trimmed, dtype=np.int64))  # 先放 CPU，forward 里会搬到 device

        # === 前向 ===
        model.zero_grad(set_to_none=True)
        preds = model(mol_batch, kmer, smiles, sequence_tensor, batch_drug_rep, batch_pro_rep)  # [B, 1] 或 [B, T]

        # === 计算损失 ===
        # 避免出现 mask 全 0 导致除 0
        valid = mask.sum()
        if valid.item() == 0:
            continue

        preds = preds.to(device)
        loss = loss_func(preds, targets) * target_weights * data_weights * mask_weight
        loss = loss.sum() / valid
        for attr in ("align_loss",):
            extra_loss = getattr(model, attr, None)
            if extra_loss is not None:
                loss = loss + extra_loss

        # === 反向 + 优化 ===
        loss.backward()
        if args.grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_sum += loss.item()
        iter_count += 1
        n_iter += 1

    if skipped_index > 0 or sanitized_batches > 0:
        debug(f"[INFO] 本轮训练批次统计 → 跳过索引越界 batch: {skipped_index}, 触发 NaN 清理 batch: {sanitized_batches}")

    return n_iter
