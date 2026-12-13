"""Build the PerturbODE training data from the raw TF Atlas (GEO GSE217460).

Combines the two original preprocessing steps (u_test.py and
tf_atlas_filtering_normalization.ipynb) into one script:

1. For each overexpressed TF, test whether the TF's own expression is higher
   than in mCherry controls (two-sided Mann-Whitney U test on counts
   normalized to 1e4 per cell).
2. Keep TFs with p < 0.1 and at least 10 cells, plus marker genes and the
   genes of the three TF Atlas reference GRNs.
3. Concatenate mCherry cells and the kept TFs' cells, normalize each cell to
   1e4 counts (no log transform; log1p is applied at training time), and write
   an .h5ad with an added obs['Group'] column (TF name, or 'mCherry').

Some behaviour of the original code is reproduced on purpose so the output
matches the file used in the paper; these spots are marked "Reproduced as-is".
One deliberate difference: the original marker list missed a comma after 'TBX3', fusing 'TBX3' and
'SALL1' into 'TBX3SALL1'. It is fixed here, which adds TBX3 (1 cell) as a perturbation group:
305 -> 306 TFs and 15,962 -> 15,963 cells compared with the paper's tf_atlas_processed.h5ad.

Usage:
    python src/tfatlas_preprocess.py \
        --input GSE217460_210322_TFAtlas_differentiated_raw.h5ad \
        --output tf_atlas_processed.h5ad \
        --pvalues p_val_utest_differentiated.json
"""

import argparse
import json
import logging

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu

GRN4_GENES = ['GRHL1', 'GRHL3', 'TFAP2C', 'TEAD1', 'TEAD2', 'TEAD3', 'TEAD4']
GRN5_GENES = ['FLI1', 'JUNB', 'JUN', 'JUND', 'ETV2']
GRN8_GENES = ['CDX1', 'CDX2', 'HOXD11', 'CDX4', 'HOXB7', 'HOXC9', 'HOXC10', 'HOXD9',
              'HOXA10', 'HOXC11', 'HOXC12', 'HOXD12', 'HOXC13']
GRN_GENES = set(GRN4_GENES + GRN5_GENES + GRN8_GENES)

ANTERIOR_POSTERIOR_GENES = ['SHH', 'HOXD4', 'HOXD12', 'HOXD10', 'HOXD3',
                            'HOXD8', 'HOXD11', 'HOXD13', 'HOXD9', 'HOXD1', 'BMP2', 'TBX2', 'TBX3',
                            # Fixed: the original code had no comma after 'TBX3', which fused
                            # 'TBX3' and 'SALL1' into 'TBX3SALL1' (see the module docstring).
                            'SALL1', 'SALL2', 'SALL3', 'SALL4',
                            'OTX2']
ENDOTHELIAL_GENES = ['PECAM1', 'CDH5', 'VWF', 'KDR', 'FLT1', 'TEK', 'CLDN5']
TROPHOBLAST_GENES = ['KRT7', 'HLA-G', 'TFAP2C', 'GATA3', 'MMP2', 'CSH1']
MARKER_GENES = set(ANTERIOR_POSTERIOR_GENES + ENDOTHELIAL_GENES + TROPHOBLAST_GENES)

CONTROL = 'mCherry'
TARGET_SUM = 1e4
P_VALUE_CUTOFF = 0.1
MIN_CELLS = 10


def overexpression_pvalues(adata):
    """Mann-Whitney U p-value per TF: TF expression in its cells vs. mCherry cells."""
    labels = adata.obs['TF'].astype(str)

    # Reproduced as-is: TF names come from the second '-' field, so a label like
    # 'TFORF2060-NKX2-1' gives 'NKX2', which is not a gene and is skipped below.
    tf_names = labels.str.split('-').str[1].unique().tolist()

    # Per-cell normalization, so normalizing once up front gives the same values
    # as normalizing each TF's cells separately (as the original script did).
    normalized = sc.pp.normalize_per_cell(adata, counts_per_cell_after=TARGET_SUM, copy=True)
    norm_labels = normalized.obs['TF'].astype(str)
    X = np.asarray(normalized.X)
    unique_labels = norm_labels.unique()

    def cells_matching(name):
        # Reproduced as-is: substring match, so e.g. 'HOXA1' also pools HOXA10/HOXA11 cells.
        matching = [label for label in unique_labels if name in label]
        return norm_labels.isin(matching).to_numpy()

    control_mask = cells_matching(CONTROL)
    gene_index = {}
    for i, gene in enumerate(normalized.var_names):
        gene_index.setdefault(gene, i)

    p_values = {}
    for tf in tf_names:
        # 'T' would substring-match every label.
        if tf in (CONTROL, 'T') or tf not in gene_index:
            continue
        g = gene_index[tf]
        _, p = mannwhitneyu(X[cells_matching(tf), g], X[control_mask, g], method='auto')
        p_values[tf] = float(p)

    return p_values, tf_names


def select_tfs(adata, p_values, tf_names):
    """TFs kept for training, in order of first appearance in the raw file."""
    exact_counts = adata.obs['TF'].astype(str).str.split('-').str[-1].value_counts()
    tf_names = set(tf_names)

    selected = []
    for tf, p in p_values.items():
        if tf in MARKER_GENES and tf in tf_names:
            selected.append(tf)
            continue
        if exact_counts.get(tf, 0) < MIN_CELLS and tf not in GRN_GENES:
            continue
        if p < P_VALUE_CUTOFF or tf in GRN_GENES:
            selected.append(tf)

    # The original concatenated TFs in set() iteration order, which changes between
    # Python processes; first-appearance order is used here so output is deterministic.
    return list(dict.fromkeys(selected))


def build_dataset(adata, selected_tfs):
    """mCherry cells followed by each selected TF's cells, normalized to 1e4 per cell."""
    exact_labels = adata.obs['TF'].astype(str).str.split('-').str[-1]

    groups = [CONTROL] + selected_tfs
    indices = [np.flatnonzero((exact_labels == group).to_numpy()) for group in groups]
    group_labels = np.concatenate([[group] * len(idx) for group, idx in zip(groups, indices)])

    out = adata[np.concatenate(indices)].copy()
    out.obs['Group'] = pd.Categorical(group_labels, categories=groups)
    sc.pp.normalize_per_cell(out, counts_per_cell_after=TARGET_SUM)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--input', required=True, help="Raw TF Atlas .h5ad (GSE217460_210322_TFAtlas_differentiated_raw.h5ad).")
    parser.add_argument('--output', required=True, help="Output .h5ad for training.")
    parser.add_argument('--pvalues', help="Optional path to save the per-TF U-test p-values as JSON.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    logging.info("Loading %s", args.input)
    adata = ad.read_h5ad(args.input)

    logging.info("Testing overexpression of each TF against %s controls", CONTROL)
    p_values, tf_names = overexpression_pvalues(adata)
    logging.info("Computed p-values for %d TFs", len(p_values))
    if args.pvalues:
        with open(args.pvalues, 'w') as f:
            json.dump(p_values, f, indent=4)

    selected_tfs = select_tfs(adata, p_values, tf_names)
    logging.info("Selected %d TFs", len(selected_tfs))

    out = build_dataset(adata, selected_tfs)
    logging.info("Writing %d cells x %d genes to %s", out.n_obs, out.n_vars, args.output)
    out.write_h5ad(args.output)


if __name__ == '__main__':
    main()
