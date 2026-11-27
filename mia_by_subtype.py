"""
Membership inference by subtype, plus output-collapse diagnostics.

Question: under DP-SGD, are the subtypes that lose the most accuracy (HER2, LumB)
also the ones most exposed to membership inference? And do the model outputs become
near-uniform at strict privacy, as THEORY.md predicts?

Attack: loss-threshold membership inference (Yeom et al., 2018). A sample's score is
its negative cross-entropy loss under the trained model. Training samples are the
"members" and held-out test samples of the same subtype are the "non-members". The
attack AUC is computed per subtype. An AUC of 0.5 means the attack cannot tell members
from non-members. DP-SGD bounds the leakage, so the question is how the bound plays out
for each subtype in practice.

Diagnostics for THEORY.md section 4 (test split, per epsilon):
  * mean maximum softmax probability (near 0.25 for four classes = near-uniform)
  * mean output entropy (ln 4 = 1.386 is uniform)
  * share of test samples predicted HER2 by the plain rule and the prior-adjusted rule

Usage (run in the same folder as dp_subtype_fairness.py):
    pip install opacus pandas scikit-learn matplotlib
    python mia_by_subtype.py --dry-run                 # plumbing check on fake data
    python -W ignore mia_by_subtype.py                 # real run, writes mia_by_subtype/

Limitations (state these in any write-up):
  * The loss-threshold attack is one simple attack. A low AUC does not prove that no
    stronger attack works.
  * A test split holds about 17 HER2 samples, so per-split HER2 AUC is noisy. Use the
    interval across splits, and note that the 10 splits resample the same 821 samples.
  * Members and non-members are scored by the same model, but the member set is about
    three times larger than the non-member set. AUC is insensitive to set sizes.
"""
import argparse
import os

import numpy as np
import pandas as pd

import dp_subtype_fairness as base

SUBTYPES = base.SUBTYPES
HER2 = SUBTYPES.index("Her2")


def losses(proba, y):
    return -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, None))


def entropy(proba):
    return -(proba * np.log(np.clip(proba, 1e-12, None))).sum(axis=1)


def noisy_prior(ytr, seed, prior_eps):
    """Same Laplace-released class prior as the main experiment."""
    rng = np.random.default_rng(1000 + seed)
    counts = np.bincount(ytr, minlength=len(SUBTYPES)).astype(float)
    noisy = np.maximum(counts + rng.laplace(0, 1.0 / prior_eps, size=len(counts)), 1.0)
    return noisy / noisy.sum()


def one_run(Xtr, ytr, Xte, yte, eps, seed, trainer, a, prior):
    # Score train and test samples with one model: the trainer returns probabilities for
    # whatever matrix it is given, so stack train on top of test.
    both = np.vstack([Xtr, Xte]).astype(np.float32)
    proba = trainer(Xtr, ytr, both, eps, seed, a.clip, a.epochs, a.batch_size, a.lr)
    p_tr, p_te = proba[: len(ytr)], proba[len(ytr):]
    l_tr, l_te = losses(p_tr, ytr), losses(p_te, yte)
    rows = []
    from sklearn.metrics import roc_auc_score
    for k, name in enumerate(SUBTYPES + ["ALL"]):
        mtr = (ytr == k) if name != "ALL" else np.ones(len(ytr), bool)
        mte = (yte == k) if name != "ALL" else np.ones(len(yte), bool)
        labels = np.r_[np.ones(mtr.sum()), np.zeros(mte.sum())]
        scores = np.r_[-l_tr[mtr], -l_te[mte]]
        rows.append(dict(group=name, mia_auc=float(roc_auc_score(labels, scores)),
                         train_loss=float(l_tr[mtr].mean()), test_loss=float(l_te[mte].mean()),
                         loss_gap=float(l_te[mte].mean() - l_tr[mtr].mean()), n_member=int(mtr.sum()),
                         n_nonmember=int(mte.sum())))
    adj = p_te / prior
    diag = dict(mean_max_prob=float(p_te.max(axis=1).mean()), mean_entropy=float(entropy(p_te).mean()),
                share_pred_her2_plain=float((p_te.argmax(axis=1) == HER2).mean()),
                share_pred_her2_adjusted=float((adj.argmax(axis=1) == HER2).mean()),
                test_accuracy_plain=float((p_te.argmax(axis=1) == yte).mean()),
                test_accuracy_adjusted=float((adj.argmax(axis=1) == yte).mean()))
    return rows, diag


def ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def plot(summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eps_vals = sorted(summ["eps"].unique(), key=lambda e: (np.isinf(e), e))
    xs = {e: i for i, e in enumerate(eps_vals)}
    labels = ["non-private" if np.isinf(e) else f"eps={e:g}" for e in eps_vals]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in SUBTYPES:
        d = summ[summ["group"] == name].sort_values("eps", key=lambda c: c.map(xs))
        ax.errorbar([xs[e] for e in d["eps"]], d["mia_auc_mean"], yerr=d["mia_auc_ci95"],
                    marker="o", capsize=3, label=name)
    ax.axhline(0.5, color="gray", linestyle=":", label="no leakage (0.5)")
    ax.set_xticks(range(len(eps_vals)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Membership inference AUC (mean, 95% CI across splits)")
    ax.set_xlabel("Privacy budget (smaller = stronger privacy)")
    ax.set_title("Loss-threshold membership inference by PAM50 subtype")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="synthetic data + sklearn model, no torch")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--eps", type=float, nargs="+", default=[8, 4, 2, 1, 0.5])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k-genes", type=int, default=500)
    ap.add_argument("--prior-eps", type=float, default=0.1)
    ap.add_argument("--out", default="mia_by_subtype")
    a = ap.parse_args()

    from sklearn.model_selection import train_test_split
    X, y = base.synthetic_data() if a.dry_run else base.load_tcga()
    trainer = base.train_dry_run if a.dry_run else base.train_torch
    os.makedirs(a.out, exist_ok=True)

    rows, diags = [], []
    for seed in range(a.seeds):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
        Xtr, Xte = base.prep_features(X[tr], X[te], a.k_genes)
        prior = noisy_prior(y[tr], seed, a.prior_eps)
        for eps in [None] + list(a.eps):
            e = np.inf if eps is None else eps
            r, d = one_run(Xtr, y[tr], Xte, y[te], eps, seed, trainer, a, prior)
            rows += [dict(seed=seed, eps=e, **x) for x in r]
            diags.append(dict(seed=seed, eps=e, **d))
        print(f"finished split {seed + 1}/{a.seeds}")

    res, dg = pd.DataFrame(rows), pd.DataFrame(diags)
    res.to_csv(f"{a.out}/results.csv", index=False)
    dg.to_csv(f"{a.out}/diagnostics_runs.csv", index=False)
    summ = (res.groupby(["eps", "group"])
            .agg(mia_auc_mean=("mia_auc", "mean"), mia_auc_ci95=("mia_auc", ci95),
                 loss_gap_mean=("loss_gap", "mean"), n_runs=("mia_auc", "size")).reset_index())
    summ.to_csv(f"{a.out}/summary.csv", index=False)
    dsum = dg.groupby("eps").mean(numeric_only=True).drop(columns="seed").reset_index()
    dsum.to_csv(f"{a.out}/diagnostics_summary.csv", index=False)
    plot(summ, f"{a.out}/mia_auc_by_subtype.png")
    print(summ.round(3).to_string(index=False))
    print("\nOutput-collapse diagnostics (mean over splits):")
    print(dsum.round(3).to_string(index=False))
    print(f"\nSaved results to {a.out}/")


if __name__ == "__main__":
    main()
