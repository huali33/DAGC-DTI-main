import os
import torch
import numpy as np
from tqdm import tqdm
from DAGC.data import MoleculeDataset
from DAGC.data import split_data, MoleculeDataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score
from DAGC.models.pretrain import pre_train
from DAGC.models.model import InteractionModel
from DAGC.data import MoleculeDataset
from DAGC.utils import makedirs
from DAGC.data import split_data 


# ============================================================
# 工具类：计算平均值
# ============================================================
class AverageMeter:
    """计算并存储平均值与当前值"""
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0


# ============================================================
# 安全 AUC 计算
# ============================================================
def safe_auc(y_true, y_pred):
    try:
        return roc_auc_score(y_true, y_pred)
    except Exception as e:
        print(f"[WARN] AUC computation failed: {e}")
        return 0.5


# ============================================================
# 评估函数
# ============================================================
def evaluate(model, data_loader, device, drug_rep, pro_rep):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            logits = model(batch, drug_rep, pro_rep)
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print("[WARN] NaN/Inf detected in logits during evaluation!")
            y_true.extend(batch.y.cpu().numpy())
            y_pred.extend(torch.sigmoid(logits).cpu().numpy())

    y_true, y_pred = np.array(y_true).flatten(), np.array(y_pred).flatten()
    auc = safe_auc(y_true, y_pred)
    aupr = average_precision_score(y_true, y_pred)
    acc = accuracy_score(y_true, (y_pred >= 0.5))
    prec = precision_score(y_true, (y_pred >= 0.5), zero_division=0)
    recall = recall_score(y_true, (y_pred >= 0.5), zero_division=0)
    return auc, aupr, acc, prec, recall


# ============================================================
# 主训练函数
# ============================================================
def run_training(args, data: MoleculeDataset, fold: int, logger, tokenizer):
    print(f"\n===== [DEBUG] Fold {fold} =====")
    save_dir = os.path.join(args.save_dir, f"fold_{fold}")
    makedirs(save_dir)

    # 样本统计
    y_all = np.array([y[0] for y in data.targets()])
    n_pos = (y_all > 0).sum()
    n_neg = (y_all == 0).sum()
    print(f"[DEBUG] Total samples={len(y_all)}, Pos={n_pos}, Neg={n_neg}, Ratio={n_pos/len(y_all):.4f}")

    # ========== GraphCL 预训练阶段 ==========
    print("[DEBUG] Running GraphCL pretraining ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drug_rep = drug_rep.to(device)
    pro_rep  = pro_rep.to(device)
    print(f"[DEBUG] drug_rep shape: {drug_rep.shape}, prot_rep shape: {pro_rep.shape}")

    # 检查 embedding 是否异常
    if torch.isnan(drug_rep).any() or torch.isinf(drug_rep).any():
        print("[ERROR] drug_rep contains NaN/Inf!")
    if torch.isnan(pro_rep).any() or torch.isinf(pro_rep).any():
        print("[ERROR] prot_rep contains NaN/Inf!")

    # ========== 检查索引一致性 ==========
    print("[DEBUG] Checking index consistency ...")
    max_drug, max_pro = drug_rep.size(0), pro_rep.size(0)
    try:
        if hasattr(data, "drug_idx") and hasattr(data, "prot_idx"):
            invalid_drug = [d for d in data.drug_idx if d >= max_drug]
            invalid_pro = [p for p in data.prot_idx if p >= max_pro]
            if invalid_drug or invalid_pro:
                print(f"[ERROR] Found invalid index! drugs={len(invalid_drug)}, prots={len(invalid_pro)}")
            else:
                print("[DEBUG] All DTI indices within range ✓")
        else:
            # fallback 检查
            n_drugs, n_prots = len(data.smiles()), len(data.sequences())
            if max_drug < n_drugs or max_pro < n_prots:
                print(f"[ERROR] dataset drug/protein count mismatch: "
                      f"drug_rep={max_drug}, prot_rep={max_pro}, "
                      f"dataset_drugs={n_drugs}, dataset_prots={n_prots}")
            else:
                print("[DEBUG] dataset size and GraphCL embeddings are consistent ✓")
    except Exception as e:
        print(f"[WARN] Skipped index consistency check due to: {e}")

    # ========== 初始化模型 ==========
    
    model = InteractionModel(args)  # ✅ 这里使用 InteractionModel（项目定义的主模型）
    model = model.to(device)
    wd = getattr(args, "weight_decay", 1e-5)
    lr = getattr(args, "init_lr", 1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # ========== 数据划分 ==========
    train_data, val_data, test_data = split_data(
    data=data,
    fold=fold,
    split_type=args.split_type,
    sizes=args.split_sizes,
    seed=args.seed,
    num_folds=args.num_folds,
    args=args,
    logger=logger
    )
    print(f"[DEBUG] Fold {fold} — train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
    print(f"[DEBUG] val positive ratio: {(np.array([y[0] for y in val_data.targets()]) > 0).mean():.4f}")

    train_loader = MoleculeDataLoader(
     dataset=train_data,
     batch_size=args.batch_size,
     num_workers=0 if len(train_data) <= args.cache_cutoff else args.num_workers,
     class_balance=args.class_balance,
     shuffle=True,
     seed=args.seed
    )
    val_loader = MoleculeDataLoader(
     dataset=val_data,
     batch_size=args.batch_size,
     num_workers=0 if len(val_data) <= args.cache_cutoff else args.num_workers
    )
    test_loader = MoleculeDataLoader(
     dataset=test_data,
     batch_size=args.batch_size,
     num_workers=0 if len(test_data) <= args.cache_cutoff else args.num_workers
    )

    # ========== 训练阶段 ==========
    best_auc, best_epoch = -float("inf"), 0
    for epoch in tqdm(range(1, args.epochs + 1)):
        model.train()
        loss_meter = AverageMeter()
        for batch in train_loader:
            batch = batch.to(device)
            logits = model(batch, drug_rep, pro_rep)  # ✅ InteractionModel 需要 drug/pro_rep 作为输入
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"[WARN] NaN/Inf detected in logits at epoch {epoch}")
            loss = model.loss_function(logits, batch.y)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[ERROR] NaN loss detected at epoch {epoch}")
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_meter.update(loss.item())

        auc, aupr, acc, prec, recall = evaluate(model, val_loader, device, drug_rep, pro_rep)
        if np.isnan(auc) or np.isinf(auc):
            print(f"[WARN] NaN or Inf AUC at epoch {epoch}, setting to 0.5")
            auc = 0.5

        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d} | Loss={loss_meter.avg:.4f} | Val AUC={auc:.4f} | AUPR={aupr:.4f}")

    print(f"Model best validation auc = {best_auc:.4f} on epoch {best_epoch}")
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_model.pt")))

    # ========== 测试阶段 ==========
    auc, aupr, acc, prec, recall = evaluate(model, test_loader, device, drug_rep, pro_rep)
    print(f"[DEBUG] Fold {fold} Test Results → AUC={auc:.4f}, AUPR={aupr:.4f}, ACC={acc:.4f}, PREC={prec:.4f}, RECALL={recall:.4f}")

    model_scores = {
        "auc": [auc],
        "aupr": [aupr],
        "acc": [acc],
        "precision": [prec],
        "recall": [recall]
    }
    Cindex = auc  # 简化设定

    return model_scores, Cindex
