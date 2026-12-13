"""Score trained PerturbODE GRNs against the ChIP-Atlas reference network (AUPRC).

Refactor of the eval_chip_atlas_PerturbODE notebooks in evaluation/grn_validation/tf-atlas/:

    early_embryonic  79 early-embryonic TFs  -> paper Fig. 6  (chip_atlas_cell_type_specific/)
    all_shared       223 genes in both TF Atlas and ChIP-Atlas -> paper Fig. 15 (chip_atlas/)

For each run, the GRN G = B_0 diag(sigmoid_scale) B_1 is restricted to the gene set and |G| is
scored against the binarized reference with sklearn's precision_recall_curve + trapezoidal auc,
exactly as in the notebooks (values agree bitwise; see verification/).

Usage:
    python src/tfatlas_evaluate.py RUN_DIR [RUN_DIR ...] [--gene-set early_embryonic] [--plot fig.png]

A run directory holds gene_index.json plus model.pt (new runs) or <dir name>.pth (old runs).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

from model import find_checkpoint, grn_matrix, load_state_dict

REPO = Path(__file__).resolve().parents[1]
# Potential source of error: no code in the old repository builds ChipAtlas_GRN.csv, so the
# ChIP-Atlas version, peak calls and score definition behind it are undocumented. It is an
# 812 x 812 table over the genes of one TF Atlas run; rows are assumed to be regulators (sources)
# and columns targets, matching G[source, target]. A transposed table would change every AUPRC.
CHIP_ATLAS_GRN = REPO / 'evaluation/chip_atlas/ChipAtlas_GRN.csv'
SHARED_GENES = REPO / 'evaluation/chip_atlas/shared_genes.json'  # 223 genes in TF Atlas and ChIP-Atlas
EDGE_CUTOFF = 0.5  # reference scores >= 0.5 count as edges

# 79 early-embryonic TFs, grouped by role; copied verbatim (same genes and order) from
# chip_atlas_cell_type_specific/eval_chip_atlas_PerturbODE.ipynb.
# Potential source of error: paper appendix A.11 says 79 genes but lists 75; it omits SOX5,
# SOX6, SOX13 and OTX2, which are included here (and were used for Fig. 6).
EARLY_EMBRYONIC_GENES = REPO / 'evaluation/chip_atlas/early_embryonic_genes.json'


def gene_set(name):
    """Genes of an evaluation set, in file order (groups of the early-embryonic file are concatenated)."""
    paths = {'early_embryonic': EARLY_EMBRYONIC_GENES, 'all_shared': SHARED_GENES}
    if name not in paths:
        raise ValueError(f"Unknown gene set '{name}'")
    with open(paths[name]) as f:
        genes = json.load(f)
    return [g for group in genes.values() for g in group] if isinstance(genes, dict) else genes


def load_reference(genes, path=CHIP_ATLAS_GRN):
    """Binary reference adjacency restricted to `genes` (rows = regulators, columns = targets)."""
    reference = pd.read_csv(path, index_col=0)
    return (reference >= EDGE_CUTOFF).astype(int).loc[genes, genes].to_numpy()


def run_grn(run_dir):
    """|G| of a run and its gene -> index map."""
    state = load_state_dict(find_checkpoint(run_dir))
    with open(Path(run_dir) / 'gene_index.json') as f:
        gene_index = json.load(f)
    G = grn_matrix(*(state[k].numpy() for k in ('B_0', 'B_1', 'sigmoid_scale')))
    return np.abs(G), gene_index


def auprc(grn, gene_index, genes, reference):
    """AUPRC of |G| on `genes` against the binary reference; self-loops are included, as before.

    Potential source of error: every gene must be in the run's gene_index. Genes are selected per
    run (highly variable genes + enforced TFs), so a run on different data or with
    --percentage-interv < 1 can miss some.
    """
    missing = [g for g in genes if g not in gene_index]
    if missing:
        raise ValueError(f"{len(missing)} evaluation genes are not in the run's genes: {missing[:10]}")
    idx = [gene_index[g] for g in genes]
    scores = grn[np.ix_(idx, idx)]
    precision, recall, _ = precision_recall_curve(reference.flatten(), scores.flatten())
    return auc(recall, precision)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('run_dirs', nargs='+', help="Run directories to score.")
    parser.add_argument('--gene-set', choices=['early_embryonic', 'all_shared'], default='early_embryonic')
    parser.add_argument('--reference', default=str(CHIP_ATLAS_GRN), help="ChIP-Atlas GRN CSV.")
    parser.add_argument('--output', help="Optional CSV of per-run AUPRC.")
    parser.add_argument('--plot', help="Optional boxplot of AUPRC vs. the random baseline (like Fig. 6).")
    args = parser.parse_args()

    genes = gene_set(args.gene_set)
    reference = load_reference(genes, args.reference)
    random_auprc = reference.mean()  # expected AUPRC of a random ranking = edge density

    results = pd.DataFrame(
        [{'run': str(d), 'auprc': auprc(*run_grn(d), genes, reference)} for d in args.run_dirs])
    print(results.to_string(index=False))
    print(f"\n{args.gene_set}: {len(genes)} genes, {int(reference.sum())} reference edges")
    print(f"median AUPRC {results['auprc'].median():.4f} (n={len(results)}); random baseline {random_auprc:.4f}")

    if args.output:
        results.to_csv(args.output, index=False)
    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.boxplot(results['auprc'], vert=False, widths=0.5)
        ax.axvline(random_auprc, color='grey', ls='--', label='random')
        ax.set_yticks([1], ['PerturbODE*'])
        ax.set_xlabel('AUPRC')
        ax.set_title(f'ChIP-Atlas validation ({len(genes)} genes)')
        ax.legend(loc='lower right')
        fig.tight_layout()
        fig.savefig(args.plot, dpi=200)


if __name__ == '__main__':
    main()
