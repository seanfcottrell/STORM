#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
STORM deconvolution of the MERFISH spots of the Li et al. benchmark
(https://github.com/leihouyeung/STdeconv_benchmark), rebuilt with their ground truth by
build_merfish_benchmark.py: squares of 100 or 50 micrometers, six cell types, 135 genes.
As in the benchmark there is no scRNA-seq reference; the annotated MERFISH cells are the
reference.

  pooled (default)     the spots of the 12 slices together, all cells of the animal as the reference
  --bregma-index i     one slice (0-11, ascending Bregma): its spots, and its cells as the reference

The pipeline is that of tests/MERFISH_Deconvolution.py: 2,000 pseudo-spots of 2-15 cells and
at most 3 types, joint embedding, mutual-nearest-neighbor and spatial graph, gene graph, the
fit, and a kNN read-out from the pseudo-spots.  The defaults are the reported configuration:
gamma 0.25, rank 30, 30 iterations, gene graph at full weight, 20 neighbors in the read-out,
seed 2.  The spatial radius is 1.5 times the bin size, which joins each square to its 8
neighbors.

    python run_merfish_benchmark.py --data <folder> --out <folder> --bin 100 [--bregma-index 0]

writes <out>/STORM_<bin>um[_slice<i>]_seed<S>.csv (spots x cell types) and
<out>/run_<bin>um[_slice<i>]_seed<S>.json with the settings and the scores of the benchmark's
metric.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))   # the STORM package
sys.path.insert(0, HERE)
from benchmark_metrics import benchmark_performance

PPI = os.path.join(HERE, "..", "..", "data", "ppi_genes_string_v12.0_sp9606_s400.csv.gz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with merfish_bench_<bin>um.h5ad and merfish_reference.h5ad (build_merfish_benchmark.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", type=int, required=True, choices=[100, 50, 20])
    ap.add_argument("--bregma-index", type=int, default=None, help="one Bregma slice (0-11, ascending) as its own dataset; default = the 12 slices pooled")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--rank", type=int, default=30)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--gene-weight", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--k-deconv", type=int, default=20, help="neighbors of the kNN read-out")
    ap.add_argument("--radius-ratio", type=float, default=1.5)
    ap.add_argument("--ppi", default=PPI)
    ap.add_argument("--spot-num", type=int, default=2000)
    ap.add_argument("--max-cells", type=int, default=15)
    ap.add_argument("--max-types", type=int, default=3)
    ap.add_argument("--k-mnn", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import scanpy as sc
    from STORM.STORM import STORM

    t0 = time.time()
    st = sc.read_h5ad(os.path.join(a.data, f"merfish_bench_{a.bin}um.h5ad"))
    ref = sc.read_h5ad(os.path.join(a.data, "merfish_reference.h5ad"))
    tag = f"{a.bin}um"
    if a.bregma_index is not None:
        br = sorted(st.obs["Bregma"].unique())[a.bregma_index]
        st = st[st.obs["Bregma"] == br].copy(); ref = ref[ref.obs["Bregma"] == br].copy(); tag = f"{a.bin}um_slice{a.bregma_index}"
    ref.obs["cell_type"] = ref.obs["cell_type"].astype("category")
    ref.obs["cell_type_idx"] = ref.obs["cell_type"].cat.codes.astype(int)
    idx_to_word = dict(enumerate(ref.obs["cell_type"].cat.categories))
    truth_types = list(st.uns["Y_true_celltypes"])
    print(f"spots {st.shape}, reference {ref.shape}, cell types {truth_types}", flush=True)

    storm = STORM(device="cpu", dtype=torch.float64, seed=a.seed)
    storm.adata_st0 = st; storm.sc_ref = ref; storm.idx_to_word_celltype = idx_to_word
    storm.generate_pseudo_spots(spot_num=a.spot_num, min_cells=2, max_cells=a.max_cells, max_cell_types=a.max_types)
    storm.build_joint_embedding(n_top_genes=7500)
    storm.build_spatial_graph_singlecell_reference_integration(radius_intra_st=a.radius_ratio * a.bin, k_mnn=a.k_mnn, mnn_metric="cosine")
    storm.preprocess_and_align_singlecell_reference_integration(n_top_genes=7500)
    storm.build_slices_singlecell_reference_integration()
    storm.build_gene_graph(a.ppi, score_threshold=650)
    t1 = time.time()
    storm.fit(rank=a.rank, gamma=a.gamma, iters=a.iters, gene_weight=a.gene_weight)
    t2 = time.time()
    storm.attach_embeddings(key="X_STORM")
    storm.deconvolve(method="lle", emb_key="X_STORM_rownorm", out_key="Y_hat", k_lle=a.k_deconv)

    kept = list(storm.adata_st.obs_names)                       # the pipeline drops spots without counts
    truth = pd.DataFrame(np.asarray(st.obsm["Y_true"], float), index=list(st.obs_names), columns=truth_types).loc[kept]
    pred = pd.DataFrame(np.asarray(storm.adata_st.obsm["Y_hat"], float), index=kept, columns=list(storm.adata_st.uns["Y_hat_celltypes"]))[truth_types]
    pred.to_csv(os.path.join(a.out, f"STORM_{tag}_seed{a.seed}.csv"))
    r = benchmark_performance(pred.values, truth.values, celltypes=truth_types)
    rec = {"dataset": "MERFISH (Li et al. benchmark)", "bin_um": a.bin, "bregma_index": a.bregma_index, "seed": a.seed,
           "n_reference_cells": int(ref.n_obs), "n_spots": int(st.n_obs), "n_spots_scored": int(len(kept)), "n_genes_model": int(len(storm.genes)),
           "settings": {k: v for k, v in vars(a).items() if k not in ("out", "data", "ppi")},
           "JSD": r["JSD"], "total_RMSE": r["Sum_RMSE"], "PCC": r["corr"], "RMSE_per_type": r["RMSE"],
           "fit_seconds": t2 - t1, "total_seconds": time.time() - t0}
    json.dump(rec, open(os.path.join(a.out, f"run_{tag}_seed{a.seed}.json"), "w"), indent=1)
    print(f"MERFISH {tag} seed {a.seed}: JSD {r['JSD']:.4f}  total RMSE {r['Sum_RMSE']:.4f}  PCC {r['corr']:.4f}  ({len(kept)} of {st.n_obs} spots)", flush=True)


if __name__ == "__main__":
    main()
