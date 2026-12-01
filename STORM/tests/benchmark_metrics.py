#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
The scoring of the spatial deconvolution benchmark of Li et al. (Nat. Commun. 2023,
https://github.com/leihouyeung/STdeconv_benchmark), ported line by line from
`evaluation & visualization/metrics.R::benchmark_performance`.

    benchmark_performance(pred, truth)      pred, truth: spots x cell types, same order

returns, as the R function does:

  JSD        the MEDIAN over spots of the Jensen-Shannon divergence (log base 2) between the
             predicted and the true composition of the spot, each divided by its own sum
             (philentropy::JSD(unit = "log2", est.prob = "empirical")); a spot whose true
             composition sums to zero scores 1; rounded to 5 decimals
  RMSE       per cell type: sqrt(mean over spots of the squared error), on the values as given
  Sum_RMSE   "total_RMSE" of the paper's tables: sqrt(sum of all squared errors / (spots x types))
  corr       Pearson correlation of all entries (cor.test(pred, truth))

The benchmark compares rows by POSITION, after putting the columns of the prediction in the
order of the ground truth.  `score_table` does the same for a folder of prediction files.

With the seqFISH+ ground truth of prepare_seqfish_truth.py this port reproduces the scores the
paper published for the 16 methods whose predictions are in the benchmark repository (same
ranking; median JSD equal to four decimals for 12 of them, total RMSE within 0.0013 for all).
"""
import numpy as np
import pandas as pd


def jsd_log2(p, q):
    """philentropy::JSD(rbind(p, q), unit = "log2", est.prob = "empirical")."""
    p = np.asarray(p, dtype=float); q = np.asarray(q, dtype=float)
    if p.sum() <= 0 or q.sum() <= 0 or (p < 0).any() or (q < 0).any():
        return np.nan
    p = p / p.sum(); q = q / q.sum(); m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log2(p / m), 0.0)
        b = np.where(q > 0, q * np.log2(q / m), 0.0)
    return float(0.5 * a.sum() + 0.5 * b.sum())


def benchmark_performance(pred, truth, celltypes=None):
    pred = np.asarray(pred, dtype=float); truth = np.asarray(truth, dtype=float)
    assert pred.shape == truth.shape, (pred.shape, truth.shape)
    n, k = pred.shape
    jsd = np.empty(n)
    for i in range(n):
        jsd[i] = jsd_log2(pred[i], truth[i]) if truth[i].sum() > 0 else 1.0
    # matrixStats::rowMins(na.rm = TRUE) of a one-column matrix turns a missing value into Inf
    jsd = np.where(np.isnan(jsd), np.inf, jsd)
    se = (pred - truth) ** 2
    rmse = np.sqrt(se.sum(0) / n)
    names = list(celltypes) if celltypes is not None else list(range(k))
    return {"JSD": float(np.round(np.quantile(jsd, 0.5), 5)), "JSD_q25": float(np.quantile(jsd, 0.25)),
            "JSD_q75": float(np.quantile(jsd, 0.75)), "JSD_mean": float(np.mean(jsd[np.isfinite(jsd)])),
            "Sum_RMSE": float(np.sqrt(se.sum() / (n * k))), "RMSE": dict(zip(names, rmse.tolist())),
            "corr": float(np.corrcoef(pred.ravel(), truth.ravel())[0, 1]), "jsd_per_spot": jsd}


def score_table(preds, truth):
    """preds: {method: DataFrame spots x cell types}; truth: DataFrame.  Rows compared by position."""
    rows = {}
    for name, p in preds.items():
        p = p.copy(); p.columns = [str(c).replace(".", "_") for c in p.columns]
        t = truth.copy(); t.columns = [str(c).replace(".", "_") for c in t.columns]
        r = benchmark_performance(p[list(t.columns)].values, t.values, celltypes=t.columns)
        rows[name] = {"JSD": r["JSD"], "total_RMSE": r["Sum_RMSE"], "PCC": r["corr"], **r["RMSE"]}
    return pd.DataFrame(rows).T
