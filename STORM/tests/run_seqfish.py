#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
STORM deconvolution of the seqFISH+ dataset of the Li et al. benchmark
(https://github.com/leihouyeung/STdeconv_benchmark; data from Zenodo 10.5281/zenodo.7674290):
71 spots x 10,000 genes, single-cell reference of 1,691 cells in six types, read from the
benchmark's own files with gene names matched exactly, as its method scripts do.

The pipeline is that of tests/MERFISH_Deconvolution.py: 2,000 pseudo-spots drawn from the
reference, joint embedding, mutual-nearest-neighbor and spatial graph, gene graph, the fit,
and a kNN read-out from the pseudo-spots.  The defaults are the reported configuration:
gamma 0.25, rank 30, 30 iterations, gene graph at full weight, 20 neighbors in the read-out,
seed 2.  The spots are a 500-unit square grid, so the spatial radius of 750 joins each spot
to its 8 neighbors.

    python run_seqfish.py --data <folder> --out <folder>

writes <out>/STORM_seqfish_seed<S>.csv (spots in the benchmark's order x cell types) and
<out>/run_seqfish_seed<S>.json with the settings and the scores of the benchmark's metric.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))   # the STORM package
sys.path.insert(0, HERE)
from benchmark_metrics import benchmark_performance

PPI = os.path.join(HERE, "..", "..", "data", "ppi_genes_string_v12.0_sp9606_s400.csv.gz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the downloaded files and the rebuilt ground truth (see README.md)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--rank", type=int, default=30)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--gene-weight", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--k-deconv", type=int, default=20, help="neighbors of the kNN read-out")
    ap.add_argument("--radius", type=float, default=750.0)
    ap.add_argument("--n-top-genes", type=int, default=7500)
    ap.add_argument("--ppi", default=PPI)
    ap.add_argument("--ppi-threshold", type=int, default=650)
    ap.add_argument("--k-mnn", type=int, default=20)
    ap.add_argument("--spot-num", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import anndata
    from STORM.STORM import STORM

    t0 = time.time()
    st = pd.read_csv(os.path.join(a.data, "Out_gene_expressions_10000genes.csv"), index_col=0)
    loc = pd.read_csv(os.path.join(a.data, "Out_rect_locations.csv"), index_col=0)
    assert list(st.index) == list(loc.index)
    ad_st = anndata.AnnData(X=sp.csr_matrix(st.values.astype(np.float32)))
    # prefixed: the pseudo-spots are named "0", "1", ... as well, and the two are concatenated
    ad_st.obs_names = [f"spot_{i}" for i in st.index]; ad_st.var_names = list(st.columns)
    ad_st.obsm["spatial"] = loc[["X", "Y"]].values.astype(float)

    sc_counts = pd.read_csv(os.path.join(a.data, "raw_somatosensory_sc_exp.txt"), sep="\t", index_col=0)
    labels = pd.read_csv(os.path.join(a.data, "somatosensory_sc_labels.txt"), header=None)[0].astype(str).values
    assert sc_counts.shape[1] == len(labels)
    sc_ref = anndata.AnnData(X=sp.csr_matrix(sc_counts.values.T.astype(np.float32)))
    sc_ref.obs_names = list(sc_counts.columns); sc_ref.var_names = list(sc_counts.index)
    sc_ref.var_names_make_unique()
    sc_ref.obs["cell_type"] = pd.Categorical(labels)
    sc_ref.obs["cell_type_idx"] = sc_ref.obs["cell_type"].cat.codes.astype(int)
    idx_to_word = dict(enumerate(sc_ref.obs["cell_type"].cat.categories))
    print(f"ST {ad_st.shape}, reference {sc_ref.shape}, cell types {list(idx_to_word.values())}", flush=True)

    storm = STORM(device="cpu", dtype=torch.float64, seed=a.seed)
    storm.adata_st0 = ad_st; storm.sc_ref = sc_ref; storm.idx_to_word_celltype = idx_to_word
    storm.generate_pseudo_spots(spot_num=a.spot_num, min_cells=2, max_cells=15, max_cell_types=3)
    storm.build_joint_embedding(n_top_genes=a.n_top_genes)
    storm.build_spatial_graph_singlecell_reference_integration(radius_intra_st=a.radius, k_mnn=a.k_mnn, mnn_metric="cosine")
    storm.preprocess_and_align_singlecell_reference_integration(n_top_genes=a.n_top_genes)
    storm.build_slices_singlecell_reference_integration()
    storm.build_gene_graph(a.ppi, score_threshold=a.ppi_threshold)
    t1 = time.time()
    storm.fit(rank=a.rank, gamma=a.gamma, iters=a.iters, gene_weight=a.gene_weight)
    t2 = time.time()
    storm.attach_embeddings(key="X_STORM")
    storm.deconvolve(method="lle", emb_key="X_STORM_rownorm", out_key="Y_hat", k_lle=a.k_deconv)

    pred = pd.DataFrame(np.asarray(storm.adata_st.obsm["Y_hat"], float), index=list(storm.adata_st.obs_names), columns=list(storm.celltype_cols))
    order = [f"spot_{i}" for i in st.index]
    missing = [i for i in order if i not in pred.index]
    if missing:
        sys.exit(f"spots dropped by the pipeline: {missing}")
    pred = pred.loc[order]; pred.index = [str(i) for i in st.index]
    pred.to_csv(os.path.join(a.out, f"STORM_seqfish_seed{a.seed}.csv"))

    truth = pd.read_csv(os.path.join(a.data, "seqfish_ground_truth_reconstructed.csv"), index_col=0)
    assert [str(i) for i in truth.index] == list(pred.index)
    r = benchmark_performance(pred[list(truth.columns)].values, truth.values, celltypes=truth.columns)
    rec = {"dataset": "seqFISH+ (Li et al. benchmark)", "seed": a.seed, "n_spots": int(pred.shape[0]), "n_genes_model": int(len(storm.genes)),
           "settings": {k: v for k, v in vars(a).items() if k not in ("out", "data", "ppi")},
           "JSD": r["JSD"], "total_RMSE": r["Sum_RMSE"], "PCC": r["corr"], "RMSE_per_type": r["RMSE"],
           "fit_seconds": t2 - t1, "total_seconds": time.time() - t0}
    json.dump(rec, open(os.path.join(a.out, f"run_seqfish_seed{a.seed}.json"), "w"), indent=1)
    print(f"seqFISH+ seed {a.seed}: JSD {r['JSD']:.4f}  total RMSE {r['Sum_RMSE']:.4f}  PCC {r['corr']:.4f}", flush=True)


if __name__ == "__main__":
    main()
