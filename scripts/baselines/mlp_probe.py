#!/usr/bin/env python3
"""MLP probe: a torch MLP head fit on frozen pragmatiq user embeddings.

The same evaluation EmbeddingProbe performs, with a multi-layer perceptron in
place of the gbdt/logistic/lightgbm estimators. The backbone never moves: this
only answers "how much does a non-linear head get out of the frozen embedding".

Point-in-time correctness is the whole ballgame here. Histories are truncated at
each user's ``eval_ts`` before embedding -- exactly what ``api.probe`` does and
what ``api.embed`` does NOT -- so the embedding can never contain the outcome
window it is being asked to predict. A label table without ``eval_ts`` (the
``aml`` full-observation task) is embedded untruncated by design.

Embeddings are the expensive part, so they are cached to ``--emb-cache``; a
second run with different MLP hyperparameters reuses them and takes seconds.

Usage:
    python scripts/baselines/mlp_probe.py \
        --shard-dir runs/quickstart/tok \
        --run runs/quickstart/runs/quickstart \
        --labels runs/quickstart/raw/labels/default_12m.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# pragmatiq, torch and sklearn are imported inside the functions that need them,
# so --help works from a source tree that has not been installed yet.


# ---------------------------------------------------------------- embeddings

def load_embeddings(
    shard_dir: Path,
    run: Path,
    labels: Path,
    device: str,
    token_budget: int,
    staleness: str | None,
    cache: Path | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (X, y, prevalence) for the labelled users, truncated at eval_ts.

    Only users that appear in the label table are embedded; the rest of the
    shard directory is skipped.
    """
    if cache is not None and cache.exists():
        blob = np.load(cache)
        X, y = blob["X"], blob["y"]
        print(f"  embeddings    reused {X.shape[0]:,} x {X.shape[1]} from {cache}")
        return X, y, float(y.mean())

    from pragmatiq.data.dataset import ShardDataset
    from pragmatiq.models.pragmatiq import PragmaModel

    # These live alongside EmbeddingProbe; api.probe imports the same helpers,
    # so the truncation here stays in step with the built-in probe.
    from pragmatiq.training.probe import (
        _load_label_table,
        cutoffs_from_labels,
        embed_users,
        staleness_to_us,
    )

    uids, lab, eval_us = _load_label_table(labels)
    staleness_us = staleness_to_us(staleness)
    if staleness_us and eval_us is None:
        raise SystemExit(f"--staleness needs an eval_ts column in {labels}")
    cutoffs = cutoffs_from_labels(uids, eval_us, staleness_us)
    if cutoffs is None:
        # aml and other full-observation tasks carry observed_through, not
        # eval_ts: there is no point-in-time cut to apply.
        print("  cutoffs       none (no eval_ts column -- full-observation task)")
    else:
        print(f"  cutoffs       {len(cutoffs):,} users truncated at eval_ts")

    model = PragmaModel.from_pretrained(run, device=device)
    ds = ShardDataset(shard_dir)
    try:
        emb = embed_users(
            model, ds, token_budget=token_budget, device=device,
            user_ids=list(uids), cutoffs=cutoffs,
        )
    finally:
        ds.close()

    rows = [(emb[u], int(l)) for u, l in zip(uids, lab) if u in emb]
    if len(rows) < 50:
        raise SystemExit(
            f"only {len(rows)} labelled users have embeddings; need >= 50. "
            f"Check that --shard-dir and --labels describe the same population.")
    X = np.stack([r[0] for r in rows]).astype(np.float32)
    y = np.asarray([r[1] for r in rows], dtype=np.int64)
    print(f"  embeddings    {X.shape[0]:,} users x {X.shape[1]} dims")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X, y=y)
        print(f"  cached to     {cache}")
    return X, y, float(y.mean())


# ---------------------------------------------------------------- the model

def build_mlp(dim: int, hidden: tuple[int, ...], dropout: float):
    """A plain MLP: [dim] -> hidden layers (GELU + dropout) -> 1 logit."""
    from torch import nn

    layers: list[nn.Module] = []
    prev = dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def train_mlp(Xtr, ytr, Xva, yva, args, dim: int):
    """Train with early stopping on validation PR-AUC; return the best model."""
    import torch
    from sklearn.metrics import average_precision_score
    from torch import nn

    torch.manual_seed(args.seed)
    model = build_mlp(dim, tuple(args.hidden), args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Class imbalance: these tasks run at single-digit prevalence, and an
    # unweighted BCE converges to predicting the majority class for everyone.
    n_pos = max(int((ytr == 1).sum()), 1)
    n_neg = int((ytr == 0).sum())
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"  pos_weight    {pos_weight.item():.1f}  ({n_pos:,} pos / {n_neg:,} neg)")

    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr.astype(np.float32)).unsqueeze(1)
    Xva_t = torch.from_numpy(Xva)

    gen = torch.Generator().manual_seed(args.seed)
    best_score, best_state, best_epoch, waited = -1.0, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen)
        total = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)

        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(Xva_t)).squeeze(1).numpy()
        score = float(average_precision_score(yva, p)) if len(np.unique(yva)) > 1 else 0.0
        if epoch % args.log_every == 0 or epoch == 1:
            print(f"    epoch {epoch:4d}  loss {total / len(perm):.4f}  val PR-AUC {score:.4f}")

        if score > best_score:
            best_score, best_epoch, waited = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= args.patience:
                print(f"    early stop at epoch {epoch} (no gain for {args.patience})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best epoch    {best_epoch}  (val PR-AUC {best_score:.4f})")
    return model


# ---------------------------------------------------------------- entry point

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard-dir", required=True, type=Path, help="tokenized shards")
    ap.add_argument("--run", required=True, type=Path, help="trained run directory")
    ap.add_argument("--labels", required=True, type=Path, help="label parquet")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--token-budget", type=int, default=16_384)
    ap.add_argument("--staleness", default=None,
                    help="drop the most recent window before each eval point, e.g. 6h, 1d")
    ap.add_argument("--emb-cache", type=Path, default=None,
                    help="npz to cache embeddings in, so hyperparameter sweeps are fast")
    # the MLP
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 64])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=10)
    # evaluation
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--val-size", type=float, default=0.2,
                    help="fraction OF THE TRAINING SPLIT held out for early stopping")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    import torch
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    print("")
    print(f"  run           {args.run}")
    print(f"  labels        {args.labels}")

    X, y, prevalence = load_embeddings(
        args.shard_dir, args.run, args.labels, args.device,
        args.token_budget, args.staleness, args.emb_cache)
    print(f"  prevalence    {prevalence:.4f}")

    strat = y if len(np.unique(y)) > 1 else None
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=strat)
    strat_tr = ytr if len(np.unique(ytr)) > 1 else None
    Xtr, Xva, ytr, yva = train_test_split(
        Xtr, ytr, test_size=args.val_size, random_state=args.seed, stratify=strat_tr)
    print(f"  split         {len(ytr):,} train / {len(yva):,} val / {len(yte):,} test")

    # An MLP is not scale-invariant (unlike the tree probes), so standardize --
    # fitted on train only, so no test statistics leak into the transform.
    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr).astype(np.float32)
    Xva = scaler.transform(Xva).astype(np.float32)
    Xte = scaler.transform(Xte).astype(np.float32)

    model = train_mlp(Xtr, ytr, Xva, yva, args, dim=X.shape[1])

    model.eval()
    with torch.no_grad():
        proba = torch.sigmoid(model(torch.from_numpy(Xte))).squeeze(1).numpy()
    both = len(np.unique(yte)) > 1
    result = {
        "probe_model": "mlp",
        "hidden": list(args.hidden),
        "probe_auc": round(float(roc_auc_score(yte, proba)), 4) if both else None,
        "probe_pr_auc": round(float(average_precision_score(yte, proba)), 4) if both else None,
        "probe_accuracy": round(float(accuracy_score(yte, (proba >= 0.5).astype(int))), 4),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "prevalence": round(prevalence, 5),
        "staleness_window": args.staleness,
    }
    print("")
    print(json.dumps(result, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
