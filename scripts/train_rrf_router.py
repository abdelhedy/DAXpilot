"""Train the Track 2B Query-Adaptive Weighted RRF MLP Router via 5-fold stratified CV.

Reads ONLY `data/synthetic_router_train.jsonl` (N = 480) plus schema metadata (`model_card.json`
and `library.yaml` for BM25 corpus IDF). Strictly isolated from `data/questions.yaml`.

Usage:
    python scripts/train_rrf_router.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_settings, load_yaml, path
from src.nlp.adaptive_router import DEFAULT_ROUTER_PATH, AdaptiveRRFRouter
from src.nlp.lexical_features import LEXICAL_DIM, extract_lexical_features, max_positive_idf
from src.nlp.schema_linking import SchemaIndex, _encoder


def load_synthetic_dataset(jsonl_path: Path) -> list[dict]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Synthetic training dataset not found: {jsonl_path}")
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_features(records: list[dict], idf_map: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute [e_q || f_lex(q)] (N, 390), soft targets (N, 2), and archetype labels (N,)."""
    cfg = load_settings()["nlp"]
    q_prefix = cfg.get("query_prefix", "")
    questions = [r["question"] for r in records]

    encoder = _encoder()
    e_q = encoder.encode([q_prefix + q for q in questions], normalize_embeddings=True).astype(np.float32)

    max_idf = max_positive_idf(idf_map)
    f_lex = np.vstack([extract_lexical_features(q, idf_map=idf_map, max_corpus_idf=max_idf) for q in questions]).astype(np.float32)

    x = np.hstack([e_q, f_lex]).astype(np.float32)
    y = np.array([r["target_weights"] for r in records], dtype=np.float32)
    archetypes = np.array([r["archetype"] for r in records])
    return x, y, archetypes, e_q


def kl_divergence_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """D_KL(targets || softmax(logits)) averaged across batch."""
    log_probs = F.log_softmax(logits, dim=-1)
    return F.kl_div(log_probs, targets, reduction="batchmean")


@torch.no_grad()
def evaluate_fold(model: AdaptiveRRFRouter, x_val: torch.Tensor, y_val: torch.Tensor) -> dict[str, float]:
    model.eval()
    logits = model.forward_logits(x_val)
    val_kl = float(kl_divergence_loss(logits, y_val).item())

    probs_clamped = model.forward(x_val, clamp=True)
    eps = 1e-7
    val_kl_clamped = float(F.kl_div(torch.log(probs_clamped.clamp(min=eps)), y_val, reduction="batchmean").item())

    pred_dir = probs_clamped.argmax(dim=-1)
    true_dir = y_val.argmax(dim=-1)
    dir_acc = float((pred_dir == true_dir).float().mean().item())
    mae = float(torch.abs(probs_clamped[:, 0] - y_val[:, 0]).mean().item())
    return {
        "val_kl": val_kl,
        "val_kl_clamped": val_kl_clamped,
        "dir_acc": dir_acc,
        "mae": mae,
    }


def train_one_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    embed_dim: int,
    idf_map: dict[str, float],
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 32,
    epochs: int = 20,
    seed: int = 42,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> tuple[AdaptiveRRFRouter, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = AdaptiveRRFRouter(
        embed_dim=embed_dim,
        lex_dim=LEXICAL_DIM,
        hidden_dim=128,
        dropout=0.15,
        tau_out=1.0,
        clamp_min=0.15,
        clamp_max=0.85,
        idf_map=idf_map,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    x_val_t = torch.from_numpy(x_val) if x_val is not None else None
    y_val_t = torch.from_numpy(y_val) if y_val is not None else None

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_seen = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model.forward_logits(xb)
            loss = kl_divergence_loss(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(xb)
            n_seen += len(xb)

        rec = {"epoch": epoch, "train_kl": epoch_loss / max(1, n_seen)}
        if x_val_t is not None and y_val_t is not None:
            rec.update(evaluate_fold(model, x_val_t, y_val_t))
        history.append(rec)

    model.eval()
    return model, history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Track 2B Adaptive RRF MLP Router with 5-fold stratified CV.")
    p.add_argument("--train-jsonl", type=Path, default=ROOT / "data" / "synthetic_router_train.jsonl")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_ROUTER_PATH)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    print(f"1. Loading synthetic training dataset: {args.train_jsonl}")
    records = load_synthetic_dataset(args.train_jsonl)
    print(f"   Loaded N = {len(records)} synthetic pairs (strictly zero access to data/questions.yaml).")

    card = json.loads(path("model_card_json").read_text(encoding="utf-8"))
    library = load_yaml("library")
    schema_idx = SchemaIndex(card, library)
    idf_map = dict(schema_idx.bm25.idf)

    print("2. Extracting BGE query embeddings (384-D) + 6-D lexical features -> 390-D router inputs...")
    x, y, archetypes, e_q = build_features(records, idf_map=idf_map)
    embed_dim = e_q.shape[1]
    majority_baseline = float(max(np.mean(y[:, 0] > y[:, 1]), np.mean(y[:, 1] >= y[:, 0])))
    print(f"   Feature matrix shape: {x.shape} | Targets shape: {y.shape} | Majority-class baseline: {100 * majority_baseline:.1f}%\n")

    print(
        f"3. Running {args.folds}-Fold Stratified Cross-Validation "
        f"(AdamW lr={args.lr}, wd={args.weight_decay}, batch_size={args.batch_size}, epochs={args.epochs})..."
    )
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_metrics = []
    oof_preds = np.zeros_like(y)

    print(f"   {'Fold':<6} | {'Train N':>7} | {'Val N':>5} | {'Train KL':>10} | {'Val KL':>10} | {'Val MAE':>9} | {'Direction Acc':>14}")
    print("   " + "-" * 77)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x, archetypes), start=1):
        model, history = train_one_model(
            x_train=x[train_idx],
            y_train=y[train_idx],
            embed_dim=embed_dim,
            idf_map=idf_map,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed + fold_idx,
            x_val=x[val_idx],
            y_val=y[val_idx],
        )
        final_ep = history[-1]
        with torch.no_grad():
            oof_preds[val_idx] = model.forward(torch.from_numpy(x[val_idx]), clamp=True).numpy()
        fold_metrics.append(final_ep)
        print(
            f"   Fold {fold_idx:<1d} | {len(train_idx):7d} | {len(val_idx):5d} | "
            f"{final_ep['train_kl']:10.5f} | {final_ep['val_kl']:10.5f} | "
            f"{final_ep['mae']:9.4f} | {100.0 * final_ep['dir_acc']:13.2f}%"
        )

    mean_kl = float(np.mean([m["val_kl"] for m in fold_metrics]))
    std_kl = float(np.std([m["val_kl"] for m in fold_metrics]))
    mean_acc = float(np.mean([m["dir_acc"] for m in fold_metrics]))
    std_acc = float(np.std([m["dir_acc"] for m in fold_metrics]))
    mean_mae = float(np.mean([m["mae"] for m in fold_metrics]))

    print("   " + "-" * 77)
    print(
        f"   CV Mean ± Std               | "
        f"{'':10s} | {mean_kl:.4f}±{std_kl:.4f} | {mean_mae:9.4f} | "
        f"{100.0 * mean_acc:6.2f}%±{100.0 * std_acc:4.2f}%"
    )

    print("\n   Out-of-Fold Mean Predicted Weights by Archetype:")
    for arch in sorted(set(archetypes)):
        mask = archetypes == arch
        p_ws, p_wd = oof_preds[mask].mean(axis=0)
        t_ws, t_wd = y[mask].mean(axis=0)
        acc_b = float(np.mean(oof_preds[mask].argmax(axis=1) == y[mask].argmax(axis=1)))
        print(
            f"   - {arch:<26s}: pred=[{p_ws:.3f}, {p_wd:.3f}] vs target=[{t_ws:.3f}, {t_wd:.3f}] "
            f"| OOF dir_acc={100.0 * acc_b:.1f}%"
        )

    print(f"\n4. Training final production router on all N = {len(records)} synthetic pairs...")
    final_router, full_hist = train_one_model(
        x_train=x,
        y_train=y,
        embed_dim=embed_dim,
        idf_map=idf_map,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )
    n_params = sum(p.numel() for p in final_router.parameters() if p.requires_grad)

    # Measure single-query CPU routing latency (< 0.5 ms target)
    for i in range(10):
        final_router.predict_weights(e_q[i], records[i]["question"])
    t0 = time.perf_counter()
    n_bench = min(200, len(records))
    for i in range(n_bench):
        final_router.predict_weights(e_q[i], records[i]["question"])
    avg_latency_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

    meta = {
        "train_samples": len(records),
        "trainable_params": n_params,
        "cv_folds": args.folds,
        "cv_val_kl_mean": round(mean_kl, 6),
        "cv_val_kl_std": round(std_kl, 6),
        "cv_direction_acc_mean": round(mean_acc, 6),
        "cv_direction_acc_std": round(std_acc, 6),
        "cv_mae_mean": round(mean_mae, 6),
        "final_train_kl": round(full_hist[-1]["train_kl"], 6),
        "cpu_routing_latency_ms": round(avg_latency_ms, 4),
    }
    saved_path = final_router.save_checkpoint(args.checkpoint, extra_meta=meta)
    print(f"   Saved checkpoint : {saved_path} ({n_params:,} trainable params)")
    print(f"   Final Train KL   : {full_hist[-1]['train_kl']:.5f}")
    print(f"   CPU Routing Time : {avg_latency_ms:.4f} ms / query (target < 0.5000 ms)")


if __name__ == "__main__":
    main()
