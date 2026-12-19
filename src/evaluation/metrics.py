"""Detection metrics. Convention: label 1 = machine / watermarked (positive), score higher => positive."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def tpr_at_fpr(y, s, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def youden_threshold(y, s):
    """Threshold maximising TPR - FPR (balanced accuracy); chosen on dev data."""
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def binary_report(y, s, thr):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pred = (s >= thr).astype(int)
    out = dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()), thr=thr)
    out["acc_neg"] = (
        float((pred[y == 0] == 0).mean()) if (y == 0).any() else np.nan
    )  # e.g. human / unwatermarked
    out["acc_pos"] = (
        float((pred[y == 1] == 1).mean()) if (y == 1).any() else np.nan
    )  # e.g. machine / watermarked
    out["bal_acc"] = np.nanmean([out["acc_neg"], out["acc_pos"]])
    out["f1"] = float(f1_score(y, pred, zero_division=0))
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, s))
        out["tpr@1%fpr"] = tpr_at_fpr(y, s)
    else:
        out["auroc"] = out["tpr@1%fpr"] = np.nan
    return out
