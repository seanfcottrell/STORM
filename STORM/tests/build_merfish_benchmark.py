#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
The MERFISH spots of the Li et al. benchmark, rebuilt from the cells, with their ground truth.

The benchmark publishes the spot counts and locations (Zenodo 10.5281/zenodo.7674290,
simMERFISH_{100,50,20}_st_{count,location}.csv) but not the cell-type shares.  They follow
from the cells of the original study (Moffitt et al. 2018, Dryad doi:10.5061/dryad.8t8s248):

  animal      Animal_ID 2 (female, naive), its 12 Bregma slices
  cells       Ambiguous, Ependymal and Pericytes are removed before binning
  grid        per slice, squares of the bin size from the smallest X and Y of the kept cells;
              a spot is named by the lower-left corner of its square
  genes       the 135 genes of the benchmark's files; spot expression = sum over its cells
  truth       share of each of six types among the cells of the square: Astrocyte,
              Endothelial (1-3), Excitatory, Inhibitory, Microglia, OD (mature + immature)

Check built in: the rebuilt expression of every benchmark spot must equal the benchmark's
count file (the script stops otherwise), so the cells of each spot, and with them the
shares, are the benchmark's.

    python build_merfish_benchmark.py --data <folder> [--sizes 100 50]

reads <folder>/Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv and
<folder>/simMERFISH_<size>_st_{count,location}.csv and writes, into <folder>,
merfish_bench_<size>um.h5ad (spots in the benchmark's order; obsm spatial = the benchmark's
locations, obsm Y_true, uns Y_true_celltypes, obs Bregma), truth_<size>um.csv, and
merfish_reference.h5ad (the kept cells of animal 2 x 135 genes: the single-cell reference).
"""
import argparse, os, sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

MERGE = {"Endothelial 1": "Endothelial", "Endothelial 2": "Endothelial", "Endothelial 3": "Endothelial",
         "OD Mature 1": "OD", "OD Mature 2": "OD", "OD Mature 3": "OD", "OD Mature 4": "OD", "OD Immature 1": "OD", "OD Immature 2": "OD"}
TYPES = ["Astrocyte", "Endothelial", "Excitatory", "Inhibitory", "Microglia", "OD"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the downloaded files (see README.md)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 50], choices=[100, 50, 20])
    a = ap.parse_args()
    cells = os.path.join(a.data, "Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv")
    d = pd.concat([c[c.Animal_ID == 2] for c in pd.read_csv(cells, chunksize=100000)], ignore_index=True)
    d["cell_type"] = d.Cell_class.astype(str).replace(MERGE)
    k = d[d.cell_type.isin(TYPES)].reset_index(drop=True)
    print(f"animal 2: {len(d)} cells, {len(k)} kept in six types; removed {d.loc[~d.cell_type.isin(TYPES), 'cell_type'].value_counts().to_dict()}")
    genes = list(pd.read_csv(os.path.join(a.data, f"simMERFISH_{a.sizes[0]}_st_count.csv"), index_col=0, usecols=[0]).index)
    E = k[genes].to_numpy(float); assert not np.isnan(E).any()
    codes = pd.Categorical(k.cell_type, categories=TYPES).codes

    ref = ad.AnnData(X=sp.csr_matrix(E.astype(np.float32)))
    ref.obs_names = [f"cell_{i}" for i in range(len(k))]; ref.var_names = genes
    ref.obs["Bregma"] = k.Bregma.values; ref.obs["cell_type"] = pd.Categorical(k.cell_type, categories=TYPES)
    ref.obs["cell_type_idx"] = codes.astype(int)
    ref.write_h5ad(os.path.join(a.data, "merfish_reference.h5ad"))

    for size in a.sizes:
        cnt = pd.read_csv(os.path.join(a.data, f"simMERFISH_{size}_st_count.csv"), index_col=0)
        loc = pd.read_csv(os.path.join(a.data, f"simMERFISH_{size}_st_location.csv"), index_col=0)
        assert list(cnt.index) == genes and list(cnt.columns) == list(loc.index)
        key = {(round(x, 3), round(y, 3)): i for i, (x, y) in enumerate(zip(loc.x, loc.y))}
        spot = np.full(len(k), -1); spot_bregma = np.full(len(loc), np.nan)
        for b, g in k.groupby("Bregma"):
            x0, y0 = g.Centroid_X.min(), g.Centroid_Y.min()
            px = np.round(x0 + np.floor((g.Centroid_X.values - x0) / size) * size, 3)
            py = np.round(y0 + np.floor((g.Centroid_Y.values - y0) / size) * size, 3)
            sidx = np.array([key.get(c, -1) for c in zip(px, py)])
            spot[g.index.values] = sidx
            assert np.isnan(spot_bregma[sidx[sidx >= 0]]).all() or (spot_bregma[sidx[sidx >= 0]] == b).all()   # a square belongs to one slice
            spot_bregma[sidx[sidx >= 0]] = b
        inb = spot >= 0
        M = sp.csr_matrix((np.ones(inb.sum()), (spot[inb], np.where(inb)[0])), shape=(len(loc), len(k)))
        n_cells = np.asarray(M.sum(1)).ravel()
        X = M @ E
        diff = np.abs(X - cnt.values.T).max(1)
        T = np.asarray((M @ sp.csr_matrix((np.ones(len(k)), (np.arange(len(k)), codes)), shape=(len(k), len(TYPES)))).todense()) / np.maximum(n_cells, 1)[:, None]
        print(f"{size:>3} um: benchmark spots {len(loc)}; rebuilt with cells {int((n_cells > 0).sum())}; counts identical (max |diff| < 1e-6) in {int((diff < 1e-6).sum())}; "
              f"largest difference {diff.max():.2e}; cells used {int(inb.sum())} of {len(k)} (the rest lie in squares the benchmark does not have); "
              f"cells per spot median {np.median(n_cells):.0f}, mean {n_cells.mean():.1f}; one-type spots {((T > 0).sum(1) == 1).mean():.1%}")
        if (diff >= 1e-6).any() or (n_cells == 0).any():
            sys.exit(f"{size} um: the rebuilt spots do not reproduce the benchmark's counts")
        s = ad.AnnData(X=sp.csr_matrix(cnt.values.T.astype(np.float32)))
        s.obs_names = list(loc.index); s.var_names = genes
        s.obsm["spatial"] = loc[["x", "y"]].to_numpy(float); s.obs["n_cells"] = n_cells.astype(int)
        s.obs["Bregma"] = spot_bregma
        s.obsm["Y_true"] = T; s.uns["Y_true_celltypes"] = TYPES
        s.write_h5ad(os.path.join(a.data, f"merfish_bench_{size}um.h5ad"))
        pd.DataFrame(T, index=loc.index, columns=TYPES).to_csv(os.path.join(a.data, f"truth_{size}um.csv"))
        print(f"       mean truth {dict(zip(TYPES, np.round(T.mean(0), 3)))}")


if __name__ == "__main__":
    main()
