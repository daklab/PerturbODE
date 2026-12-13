import random
from dataclasses import dataclass

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp


@dataclass
class PerturbData:
    genes: list            # gene order of every matrix below (= model input dimensions)
    initial: np.ndarray    # mCherry control cells: the ODE's initial states
    train: dict            # TF -> training cells, in training order
    validation: dict       # TF -> validation cells (only TFs with >= 100 cells)
    test: dict             # TF -> held-out cells (only when trajectory_inference=True)

    @property
    def gene_index(self):
        return {gene: i for i, gene in enumerate(self.genes)}


def is_log_transformed(adata):
    if "log1p" in adata.uns:
        return True
    X = adata.X
    vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
    return vals.max() < 50  



def load_tfatlas(path, control_key, heldout_tfs, condition_key = 'Group', n_top_genes=500, trajectory_inference=False,
                 percentage_interv=1.0, gene_order=None, min_cells_for_validation = 100, train_fraction = 0.8 ):
    """Log-transform, select genes and split the preprocessed TF Atlas into train/validation sets.

    control_key: the adata.obs['condition'] 

    Consumes Python `random` (TF order) and NumPy's global RNG (splits), so seed both first.

    gene_order: optional list of genes (e.g. from an old run's gene_index.json) to use as the
        model's gene order. It must contain exactly the selected genes. Without it, genes are
        sorted alphabetically. The old code used list(set(...)) order, which changes with
        PYTHONHASHSEED; passing an old run's order reproduces that run's data exactly.
    """
    adata = ad.read_h5ad(path)

    if not is_log_transformed(adata):
        sc.pp.log1p(adata)

    # Cells are matched on the last '-' field of obs['TF'] (e.g. 'TFORF3021-DLX4' -> 'DLX4'),
    # exactly like the old loader; obs['Group'] only provides the TF list and its order.
    labels = adata.obs['TF'].astype(str).str.split('-').str[-1].to_numpy()

    tf_list = list(adata.obs[condition_key].unique())
    tf_list.remove(control_key)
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

    selected = {gene for gene in hvg}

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
            if len(cells) >= min_cells_for_validation:
                order = np.random.permutation(len(cells))
                n_train = int(train_fraction * len(cells))
                train[tf] = cells[order[:n_train]]
                validation[tf] = cells[order[n_train:]]
            else:
                train[tf] = cells
        if trajectory_inference and tf in heldout:
            test[tf] = cells

    initial = X[labels == control_key]
    return PerturbData(genes=genes, initial=initial, train=train, validation=validation, test=test)


def add_diffusion_noise(train, std=0.3):
    """Diffused copies of each TF's training cells: x + N(0, std^2), drawn from NumPy's global RNG.

    Same draws as the old per-cell loop: the legacy RandomState normal stream does not depend on
    how the draws are chunked. Noise is drawn once before training and reused every epoch.
    """
    return {tf: (cells + np.random.normal(0, std, cells.shape)).astype(np.float32)
            for tf, cells in train.items()}
