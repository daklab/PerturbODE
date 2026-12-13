"""Train PerturbODE on the preprocessed TF Atlas (GRN inference setting of the ChIP-Atlas figure).

Refactor of run_tf-atlas_PerturbODE.py + train.train_diffusion_single_interv from src_old/neural_ode,
restricted to the configuration of src_old/neural_ode/run/run.sh:

    --train_mode diffusion --ode_version nonlinear_sigmoid_scale --var_perturb True --reg L1
    --perfect_intervention False --trajectory_inference False --numerical_method dopri5
    --loss Wasserstein --learn_rate 0.001 --latent_dim 200 --t_flow 1 --sparsity_coefficient 0.001

Defaults below reproduce that configuration. With the same seed, input file, device and gene order
(--gene-order), the trained parameters are bitwise identical to the old code's (see verification/).

Usage:
    python src/tfatlas_train.py --data tf_atlas_processed.h5ad --out-dir runs --seed 0

Outputs in <out-dir>/<run-name>/: model.pt (state dict), gene_index.json, config.json,
losses.csv (per-epoch mean train/diffused/validation loss) and train.log.
"""

import argparse
import csv
import json
import logging
import os
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torchdiffeq
from geomloss import SamplesLoss

from model import PerturbODE, save_run
from tf_atlas_data import DEFAULT_HELDOUT_TFS, add_diffusion_noise, load_tfatlas


def set_seeds(seed):
    """Same seeding as the old set_all_seeds. PYTHONHASHSEED is not set: it only takes effect at
    interpreter start-up, and nothing in this code depends on hash order any more."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def ode_step(model, optimizer, loss_fn, y0, t, target, l1_coefficient, method, train):
    """One ODE solve from y0 over t, loss against target, and (if train) one optimizer step.

    Returns the loss, or None when the solve output has fewer than 3 dimensions.
    """
    with torch.set_grad_enabled(train):
        # Potential source of error: plain backpropagation through the solver; the paper's
        # appendix A.2 describes the adjoint method, which the code does not use.
        output = torchdiffeq.odeint(model, y0, t, method=method)
        # Reproduced as-is: squeeze() also drops the cell axis when y0 holds a single cell, which
        # trips this check. This happens in the diffused step of TFs with exactly 1 training cell
        # (y0 = that cell), so those TFs get no diffused step. The old code logged it as loss -1.
        output = output.squeeze()
        if output.dim() < 3:
            return None
        prediction = output[-1, :, :]
        # Argument order (target, prediction) kept: the Sinkhorn loss is not exactly symmetric.
        loss = loss_fn(target, prediction)
        if l1_coefficient:
            # L1 on B_0 (= B in the paper); also added to the validation loss, as in the old code.
            loss = loss + l1_coefficient * torch.sum(torch.abs(model.B_0.flatten()))
        if train:
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    return loss


def train(model, data, noisy_train, device, *, lr, l1_coefficient, blur, t_end, t_flow, t_steps,
          method, perfect_intervention, max_epochs, patience, max_hours, losses_path,
          over_expression=True, interventions=None):
    """Train `model` on every condition of data.train, with early stopping on data.validation.

    interventions: optional mapping condition -> gene index or list of gene indices (combinatorial
        perturbations: all listed genes are perturbed together). Default: each condition is a gene
        name, perturbed alone via data.gene_index (the TF Atlas setting). Matches the old multi-gene
        trainer, src_original/neural_ode/train.train_diffusion_multiple_interv. Its earlier version
        (src_og, before commit 7d32ae3) reset the intervention inside the loop over a condition's genes,
        so it applied only the last gene.
    """
    targets = data.gene_index if interventions is None else interventions
    optimizer = torch.optim.Adam(model.parameters(), amsgrad=True, lr=lr)
    loss_fn = SamplesLoss(loss='sinkhorn', p=2, blur=blur)

    # Built on the CPU and then moved, as in the old code: CUDA's linspace can round differently.
    T = torch.linspace(0., t_end, t_steps).to(device)
    t_diffused = torch.linspace(0., t_flow, t_steps).to(device)

    def to_tensor(x):
        return torch.tensor(x, device=device, dtype=torch.float32)

    initial = to_tensor(data.initial)
    train_cells = {tf: to_tensor(x) for tf, x in data.train.items()}
    noisy_cells = {tf: to_tensor(x) for tf, x in noisy_train.items()}
    validation_cells = {tf: to_tensor(x) for tf, x in data.validation.items()}

    best_val_loss = float('inf')
    epochs_without_improvement = 0
    start = time.perf_counter()

    with open(losses_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'mean_train_loss', 'mean_diffused_loss', 'mean_val_loss', 'seconds'])

        for epoch in range(1, max_epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            train_losses, diffused_losses = [], []
            for tf, target in train_cells.items():
                model.set_intervention(targets[tf], over_expression=over_expression, perfect=perfect_intervention)
                # Step 1: push the mCherry controls to t_end and match the TF's cells.
                loss = ode_step(model, optimizer, loss_fn, initial, T, target, l1_coefficient, method, train=True)
                # Step 2 (diffusion regularization): start from the noised TF cells, integrate
                # only to t_flow and match the same cells, encouraging stable end states.
                loss_diffused = ode_step(model, optimizer, loss_fn, noisy_cells[tf], t_diffused, target,
                                         l1_coefficient, method, train=True)
                train_losses.append(loss.item())
                if loss_diffused is None:
                    logging.info("%s: train loss %.4f, diffused step skipped (single cell)", tf, loss.item())
                    continue
                diffused_losses.append(loss_diffused.item())
                logging.info("%s: train loss %.4f, diffused loss %.4f", tf, loss.item(), loss_diffused.item())

            model.eval()
            val_losses = []
            for tf, target in validation_cells.items():
                model.set_intervention(targets[tf], over_expression=over_expression, perfect=perfect_intervention)
                loss = ode_step(model, optimizer, loss_fn, initial, T, target, l1_coefficient, method, train=False)
                val_losses.append(loss.cpu().detach().numpy())
            # np.mean over float32 scalars, as in the old code (decides early stopping).
            mean_val_loss = np.mean(val_losses)

            seconds = time.perf_counter() - epoch_start
            writer.writerow([epoch, np.mean(train_losses), np.mean(diffused_losses), float(mean_val_loss), round(seconds, 1)])
            f.flush()
            logging.info("Epoch %d took %.1fs. Validation loss: %.4f.", epoch, seconds, mean_val_loss)

            # Reproduced as-is: the old code stored `best_params = model.state_dict()`, which holds
            # references to the live parameters, so "restoring the best checkpoint" was a no-op and
            # the saved model is the one from the last epoch, not the best validation epoch.
            if mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    logging.info("Validation loss did not improve for %d epochs. Stopping.", patience)
                    break

            # Potential source of error: a wall-clock limit makes the number of epochs (and so the
            # result) depend on hardware speed. With max_epochs=150 the paper-config run stopped
            # early after 143 epochs (~14 h on an L40S), well inside the 24 h default.
            if time.perf_counter() - start > 3600 * max_hours:
                logging.info("Stopping: exceeded %s hours.", max_hours)
                break


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data', required=True, help="Preprocessed TF Atlas .h5ad (output of tfatlas_preprocess.py).")
    parser.add_argument('--out-dir', required=True, help="Directory in which the run folder is created.")
    parser.add_argument('--run-name', help="Run folder name (default: seed<seed>_<timestamp>).")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gene-order', help="gene_index.json of an old run, to reproduce that run's gene order exactly.")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--n-modules', type=int, default=200, help="Hidden units / gene modules (old --latent_dim).")
    parser.add_argument('--n-top-genes', type=int, default=500, help="Highly variable genes added to the enforced genes.")
    parser.add_argument('--heldout-tfs', nargs='*', default=DEFAULT_HELDOUT_TFS,
                        help="TFs excluded from training (default: the list of the ChIP-Atlas figure run; see tfatlas_data.py).")
    parser.add_argument('--percentage-interv', type=float, default=1.0, help="Fraction of TFs used (power analysis).")
    parser.add_argument('--l1', type=float, default=0.001, help="L1 coefficient on B_0; 0 = no L1 (old --reg none).")
    # Potential source of error: the paper (A.2) states lr = 1e-4, but run.sh used 1e-3.
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--blur', type=float, default=0.05, help="Sinkhorn entropic blur.")
    parser.add_argument('--noise-std', type=float, default=0.3, help="Std of the diffusion noise.")
    parser.add_argument('--t-end', type=float, default=25.0, help="Integration time for the main step.")
    # Potential source of error: the paper (A.2) states t = 0.1 for diffused training; run.sh used 1.
    parser.add_argument('--t-flow', type=float, default=1.0, help="Integration time for the diffused step.")
    parser.add_argument('--t-steps', type=int, default=50, help="Time points in each solve.")
    parser.add_argument('--method', default='dopri5', help="torchdiffeq solver.")
    parser.add_argument('--perfect-intervention', action='store_true')
    parser.add_argument("--over-expression", action=argparse.BooleanOptionalAction, default=True,
                        help="Perturbations are over-expression (f=+1); --no-over-expression for knock-out (f=-1).")
    parser.add_argument('--max-epochs', type=int, default=150)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--max-hours', type=float, default=24)
    return parser.parse_args()


def main():
    args = parse_args()
    run_name = args.run_name or f"seed{args.seed}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(args.out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(filename=run_dir / 'train.log', level=logging.INFO, format='%(asctime)s %(message)s')
    logging.getLogger().addHandler(logging.StreamHandler())

    gene_order = None
    if args.gene_order:
        with open(args.gene_order) as f:
            index = json.load(f)
        gene_order = sorted(index, key=index.get)

    # Random numbers are consumed in the old order: seed -> data (TF order, splits) -> diffusion
    # noise -> model initialization. Changing this order changes the result.
    set_seeds(args.seed)
    data = load_tfatlas(args.data, n_top_genes=args.n_top_genes, heldout_tfs=args.heldout_tfs,
                        percentage_interv=args.percentage_interv, gene_order=gene_order)
    noisy_train = add_diffusion_noise(data.train, std=args.noise_std)
    model = PerturbODE(len(data.genes), n_modules=args.n_modules, device=args.device)
    logging.info("%d genes, %d control cells, %d training TFs, %d validation TFs",
                 len(data.genes), len(data.initial), len(data.train), len(data.validation))

    config = vars(args) | {
        'run_dir': str(run_dir),
        'n_genes': len(data.genes),
        'training_tfs': list(data.train),
        'torch': torch.__version__,
        'cuda_device': torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
        'python': platform.python_version(),
        'hostname': platform.node(),
        'pythonhashseed': os.environ.get('PYTHONHASHSEED'),
    }

    train(model, data, noisy_train, args.device, lr=args.lr, l1_coefficient=args.l1, blur=args.blur,
          t_end=args.t_end, t_flow=args.t_flow, t_steps=args.t_steps, method=args.method,
          perfect_intervention=args.perfect_intervention, over_expression=args.over_expression, max_epochs=args.max_epochs,
          patience=args.patience, max_hours=args.max_hours, losses_path=run_dir / 'losses.csv')

    save_run(model, run_dir, data.genes, config)
    logging.info("Saved %s", run_dir)


if __name__ == '__main__':
    main()
