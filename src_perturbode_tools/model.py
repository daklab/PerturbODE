"""PerturbODE model (paper Eq. 1, imperfect shift intervention with learned strengths: PerturbODE*).

Refactor of `ODE_nonlinear_sigmoid_scale_variable_perturb` in src_old/neural_ode/models/ode_nn.py.
Parameter names, creation order and the forward computation are kept identical so that a seeded
run gives bitwise-identical results to the old code, and old state dicts load unchanged.

Paper notation -> code:  B (l x d) = B_0.T,  A (d x l) = B_1.T,  alpha = sigmoid_scale,
beta = softplus(K),  W = diag(relu(W) + 0.01),  s_r = perturb_strength,  delta_j = f.
"""

import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PerturbODE(nn.Module):

    def __init__(self, n_genes, n_modules=200, device='cpu'):
        super().__init__()
        # Parameters are drawn in the old order: B_1, B_0, W from NumPy's global RNG (float64,
        # cast to float32 below), then K and sigmoid_scale from torch's RNG *on `device`*.
        # Potential source of error: the CUDA and CPU generators differ, so the same seed gives a
        # different initialization (and result) on GPU vs. CPU.
        self.B_1 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(n_modules, n_genes))))
        self.B_0 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(n_genes, n_modules))))
        self.W = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(1, n_genes))))
        self.perturb_strength = nn.Parameter(torch.ones(n_genes, device=device))
        self.K = nn.Parameter(torch.randn(1, n_modules, device=device) * 0.001)
        self.sigmoid_scale = nn.Parameter(torch.randn(1, n_modules, device=device) * 0.001)

        # Per-intervention state, set before each ODE solve (see set_intervention).
        # f: one-hot vector of the overexpressed gene. intervention: 0 on genes whose regulatory
        # input is removed (perfect intervention), 1 elsewhere.
        self.register_buffer('f', torch.zeros(n_genes, device=device), persistent=False)
        self.register_buffer('intervention', torch.ones(n_genes, device=device), persistent=False)

        # Same as the old `.to(device).type(torch.(cuda.)FloatTensor)`: float64 -> float32 on device.
        self.to(device).float()

    def set_intervention(self, gene_index, over_expression = True, perfect=False):
        """Perturb gene_index: one index, or a list of indices for a combinatorial perturbation."""
        self.f.zero_()

        if over_expression: 
            self.f[gene_index] = 1
        else: 
            self.f[gene_index] = -1

        self.intervention.fill_(1)
        if perfect:
            self.intervention[gene_index] = 0

    def forward(self, t, y):
        # Kept op-for-op identical to the old model. The diagonal matrix products could be
        # elementwise products (much cheaper for d=812), but that changes floating-point rounding
        # in the gradients and would break bitwise reproducibility of existing results.
        diag_intervention = torch.diagflat(self.intervention)
        diag_perturb_eye = torch.diagflat(self.f)
        diag_W = torch.diagflat(torch.relu(self.W) + 0.01)
        K_non_negative = F.softplus(self.K)
        return (torch.sigmoid(self.sigmoid_scale * (y @ self.B_0 - K_non_negative)) @ self.B_1 @ diag_intervention
                - y @ diag_W + self.perturb_strength @ diag_perturb_eye)

    def grn(self):
        """Gene x gene GRN, G[i, j] = effect of gene i on gene j (see grn_matrix)."""
        return grn_matrix(*(p.detach().cpu().numpy() for p in (self.B_0, self.B_1, self.sigmoid_scale)))


def grn_matrix(B_0, B_1, sigmoid_scale):
    """G = B_0 diag(sigmoid_scale) B_1, as computed by the old evaluation notebooks.

    The product B_0 * scale is taken in float32 and the matrix product in float64, matching the
    old column loop into an np.zeros (float64) buffer, so values agree bitwise with old results.
    """
    B_0_scaled = (B_0 * sigmoid_scale[0]).astype(np.float64)
    return B_0_scaled @ B_1.astype(np.float64)


def save_run(model, run_dir, genes, config):
    run_dir = Path(run_dir)
    torch.save(model.state_dict(), run_dir / 'model.pt')
    with open(run_dir / 'gene_index.json', 'w') as f:
        json.dump({gene: i for i, gene in enumerate(genes)}, f, indent=4)
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=4)


def load_state_dict(path):
    """State dict from a new `model.pt` or from an old run's pickled `<timestamp>.pth`."""
    path = Path(path)
    if path.name == 'model.pt':
        return torch.load(path, map_location='cpu')
    with _legacy_classes():
        model = torch.load(path, map_location='cpu')
    return {name: tensor for name, tensor in model.state_dict().items()}


def find_checkpoint(run_dir):
    """model.pt for new runs; <dir name>.pth for old runs (the old naming convention)."""
    run_dir = Path(run_dir)
    for path in (run_dir / 'model.pt', run_dir / f'{run_dir.name}.pth'):
        if path.exists():
            return path
    raise FileNotFoundError(f"No model.pt or {run_dir.name}.pth in {run_dir}")


@contextmanager
def _legacy_classes():
    """Old checkpoints pickle the whole module as `models.ode_nn.<class>`; provide stand-ins so
    they unpickle without the old source tree on sys.path. Only the parameters are used."""
    stub = types.ModuleType('models.ode_nn')
    for name in ('ODE_nonlinear_sigmoid_scale_variable_perturb', 'ODE_nonlinear_sigmoid_scale',
                 'ODE_nonlinear_sigmoid'):
        setattr(stub, name, type(name, (nn.Module,), {}))
    package = types.ModuleType('models')
    package.ode_nn = stub
    saved = {key: sys.modules.get(key) for key in ('models', 'models.ode_nn')}
    sys.modules.update({'models': package, 'models.ode_nn': stub})
    try:
        yield
    finally:
        for key, module in saved.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module
