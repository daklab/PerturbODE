"""Load the preprocessed TF Atlas for PerturbODE training.

Refactor of `load_tf_atlas` and `load_data_brownian` from src_old/neural_ode/utils.py. Given the same
input file, seed and gene order, the arrays returned here are bitwise identical to the old code's
(see verification/). Random numbers are drawn in the same order as the old code, so callers must
keep the call order: seed -> load_tfatlas -> add_diffusion_noise -> model init.
"""

import random
from dataclasses import dataclass

import anndata as ad
import numpy as np
import scanpy as sc

CONTROL = 'mCherry'

GRN4_GENES = ['GRHL1', 'GRHL3', 'TFAP2C', 'TEAD1', 'TEAD2', 'TEAD3', 'TEAD4']
GRN5_GENES = ['FLI1', 'JUNB', 'JUN', 'JUND', 'ETV2']
GRN8_GENES = ['CDX1', 'CDX2', 'HOXD11', 'CDX4', 'HOXB7', 'HOXC9', 'HOXC10', 'HOXD9',
              'HOXA10', 'HOXC11', 'HOXC12', 'HOXD12', 'HOXC13']
GRN_GENES = GRN4_GENES + GRN5_GENES + GRN8_GENES

ANTERIOR_POSTERIOR_GENES = ['SHH', 'HOXD4', 'HOXD12', 'HOXD10', 'HOXD3', 'HOXD8', 'HOXD11', 'HOXD13',
                            'HOXD9', 'HOXD1', 'BMP2', 'TBX2', 'TBX3', 'SALL1', 'SALL2', 'SALL3',
                            'SALL4', 'OTX2']
ENDOTHELIAL_GENES = ['PECAM1', 'CDH5', 'VWF', 'KDR', 'FLT1', 'TEK', 'CLDN5']
TROPHOBLAST_GENES = ['KRT7', 'HLA-G', 'TFAP2C', 'GATA3', 'MMP2', 'CSH1']
MARKER_GENES = ANTERIOR_POSTERIOR_GENES + ENDOTHELIAL_GENES + TROPHOBLAST_GENES

# Held-out TFs. Potential source of error: the old loader drops these TFs from training even in
# GRN-inference mode (trajectory_inference=False), so they are never perturbed when learning the GRN,
# and the list in use changed after the paper's ChIP-Atlas run:
#  - CHIP_ATLAS_RUN_HELDOUT_TFS: used by the run behind the ChIP-Atlas figures (2026-09-01 19:40:35),
#    recovered from zlin's cached bytecode of the run script and the TFs missing from that run's log.
#    Training with it reproduces the run's logged losses exactly. ASCL1, CDX1 and MESP1 are in the
#    79-gene evaluation set. This is the default, so that the figure is reproduced.
#  - TABLE2_HELDOUT_TFS: the list in the copied src_old/neural_ode run script (edited the day after that
#    run), i.e. the 10 unseen TFs of paper Table 2. ID1, ASCL1, TEAD1 and MSX2 are in the 79-gene set.
CHIP_ATLAS_RUN_HELDOUT_TFS = ['ASCL1', 'KLF1', 'NHLH1', 'KLF5', 'ZNF468', 'MITF', 'CDX1', 'GLIS1',
                              'LHX3', 'MESP1']
TABLE2_HELDOUT_TFS = ['ID1', 'SETDB1', 'ASCL1', 'TEAD1', 'IRF3', 'MSX2', 'KCNIP4', 'ZNF69',
                      'ZBTB37', 'POU2AF1']
DEFAULT_HELDOUT_TFS = CHIP_ATLAS_RUN_HELDOUT_TFS

MIN_CELLS_FOR_VALIDATION = 100
TRAIN_FRACTION = 0.8


@dataclass
class TFAtlasData:
    genes: list            # gene order of every matrix below (= model input dimensions)
    initial: np.ndarray    # mCherry control cells: the ODE's initial states
    train: dict            # TF -> training cells, in training order
    validation: dict       # TF -> validation cells (only TFs with >= 100 cells)
    test: dict             # TF -> held-out cells (only when trajectory_inference=True)

    @property
    def gene_index(self):
        return {gene: i for i, gene in enumerate(self.genes)}


def load_tfatlas(path, n_top_genes=500, heldout_tfs=DEFAULT_HELDOUT_TFS, trajectory_inference=False,
                 percentage_interv=1.0, gene_order=None):
    """Log-transform, select genes and split the preprocessed TF Atlas into train/validation sets.

    Consumes Python `random` (TF order) and NumPy's global RNG (splits), so seed both first.

    gene_order: optional list of genes (e.g. from an old run's gene_index.json) to use as the
        model's gene order. It must contain exactly the selected genes. Without it, genes are
        sorted alphabetically. The old code used list(set(...)) order, which changes with
        PYTHONHASHSEED; passing an old run's order reproduces that run's data exactly.
    """
    adata = ad.read_h5ad(path)
    sc.pp.log1p(adata)

    # Cells are matched on the last '-' field of obs['TF'] (e.g. 'TFORF3021-DLX4' -> 'DLX4'),
    # exactly like the old loader; obs['Group'] only provides the TF list and its order.
    labels = adata.obs['TF'].astype(str).str.split('-').str[-1].to_numpy()

    tf_list = list(adata.obs['Group'].unique())
    tf_list.remove(CONTROL)
    # Potential source of error: the sample depends on the order of groups in the input file.
    # tfatlas_preprocess.py orders groups by first appearance, the paper's file used set() order,
    # so the same seed gives different (equally valid) splits on the two files.
    tf_list = random.sample(tf_list, int(len(tf_list) * percentage_interv))

    tf_cells = {tf: np.flatnonzero(labels == tf) for tf in tf_list}

    # Highly variable genes on the log data of all perturbed cells, concatenated in tf_list order
    # (cell order can shift float sums, so it is kept as in the old code).
    hvg_data = ad.concat([adata[tf_cells[tf]] for tf in tf_list], axis=0)
    sc.pp.highly_variable_genes(hvg_data, flavor='seurat', n_top_genes=n_top_genes)
    hvg = set(hvg_data.var_names[hvg_data.var['highly_variable']])
    del hvg_data

    enforced = set(tf_list) | set(MARKER_GENES) | set(GRN_GENES)
    selected = {gene for gene in hvg | enforced if gene in adata.var_names}
    if gene_order is None:
        genes = sorted(selected)
    else:
        genes = list(gene_order)
        if set(genes) != selected or len(genes) != len(selected):
            raise ValueError("gene_order does not contain exactly the selected genes "
                             f"({len(selected)} expected, {len(genes)} given).")

    # Potential source of error: duplicated gene names in var_names would make this pick the
    # first occurrence; the TF Atlas has unique names.
    gene_positions = adata.var_names.get_indexer(genes)
    X = adata.X[:, gene_positions]
    del adata

    heldout = set(heldout_tfs)
    train, validation, test = {}, {}, {}
    for tf in tf_list:
        cells = X[tf_cells[tf]]
        # TFs whose cells are all zero on the selected genes are dropped silently.
        if np.all(cells == 0):
            continue
        if tf not in heldout:
            if len(cells) >= MIN_CELLS_FOR_VALIDATION:
                order = np.random.permutation(len(cells))
                n_train = int(TRAIN_FRACTION * len(cells))
                train[tf] = cells[order[:n_train]]
                validation[tf] = cells[order[n_train:]]
            else:
                train[tf] = cells
        if trajectory_inference and tf in heldout:
            test[tf] = cells

    initial = X[labels == CONTROL]
    return TFAtlasData(genes=genes, initial=initial, train=train, validation=validation, test=test)


def add_diffusion_noise(train, std=0.3):
    """Diffused copies of each TF's training cells: x + N(0, std^2), drawn from NumPy's global RNG.

    Same draws as the old per-cell loop: the legacy RandomState normal stream does not depend on
    how the draws are chunked. Noise is drawn once before training and reused every epoch.
    """
    return {tf: (cells + np.random.normal(0, std, cells.shape)).astype(np.float32)
            for tf, cells in train.items()}
