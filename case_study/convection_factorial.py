import argparse
import csv
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.PINN import Model as PINNModel
from util import get_data, get_n_params
from case_study.soap_optimizer import SOAP


LOSS_KEYS = ("res", "bc", "ic")


class InstrumentedLBFGS(torch.optim.LBFGS):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.last_diagnostics = {}

    def step(self, closure):
        closure_calls = 0
        loss_values = []
        params_before = flatten_params(self._params).detach()
        state = self.state.get(self._params[0], {})
        n_iter_before = int(state.get("n_iter", 0))
        func_evals_before = int(state.get("func_evals", 0))

        def wrapped_closure():
            nonlocal closure_calls
            closure_calls += 1
            loss = closure()
            loss_values.append(safe_float(loss.detach()))
            return loss

        loss = super().step(wrapped_closure)

        state = self.state.get(self._params[0], {})
        n_iter_after = int(state.get("n_iter", 0))
        func_evals_after = int(state.get("func_evals", 0))
        params_after = flatten_params(self._params).detach()
        update_norm = torch.linalg.norm(params_after - params_before).item()
        grad_norm = full_grad_norm(self._params)
        group = self.param_groups[0]
        inner_iterations = n_iter_after - n_iter_before
        func_evals = func_evals_after - func_evals_before

        stop_reason = "unknown"
        if grad_norm <= group["tolerance_grad"]:
            stop_reason = "tolerance_grad"
        elif update_norm <= group["tolerance_change"]:
            stop_reason = "tolerance_change_or_small_update"
        elif inner_iterations >= group["max_iter"]:
            stop_reason = "max_iter"
        elif group["max_eval"] is not None and func_evals >= group["max_eval"]:
            stop_reason = "max_eval"

        self.last_diagnostics = {
            "lbfgs_closure_calls": closure_calls,
            "lbfgs_inner_iterations": inner_iterations,
            "lbfgs_func_evals": func_evals,
            "lbfgs_final_loss": safe_float(loss.detach() if torch.is_tensor(loss) else loss),
            "lbfgs_grad_norm": grad_norm,
            "lbfgs_update_norm": update_norm,
            "lbfgs_stop_reason": stop_reason,
            "lbfgs_first_loss": loss_values[0] if loss_values else math.nan,
            "lbfgs_last_closure_loss": loss_values[-1] if loss_values else math.nan,
        }
        return loss


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convection PINN precision/optimizer factorial case study."
    )
    parser.add_argument("--beta", type=int, choices=[30, 50], required=True)
    parser.add_argument("--precision", choices=["fp32", "fp64"], required=True)
    parser.add_argument("--optimizer", choices=["lbfgs", "adam", "soap"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--grid-size", type=int, default=401)
    parser.add_argument("--test-grid-size", type=int, default=101)
    parser.add_argument("--tolerance-change", type=float, default=1e-10)
    parser.add_argument("--tolerance-grad", type=float, default=1e-8)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--outdir", default="results/convection_case_study")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--soap-lr", type=float, default=1e-3)
    parser.add_argument("--lbfgs-lr", type=float, default=1.0)
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--lbfgs-history-size", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layer", type=int, default=4)
    parser.add_argument("--log-plots", action="store_true")
    return parser.parse_args()


def set_seed(seed, device):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested):
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def dtype_for_precision(precision):
    return torch.float64 if precision == "fp64" else torch.float32


def init_weights(module):
    if isinstance(module, nn.Linear):
        torch.nn.init.xavier_uniform_(module.weight)
        module.bias.data.fill_(0.0)


def build_model(args, dtype, device):
    model = PINNModel(
        in_dim=2,
        hidden_dim=args.hidden_dim,
        out_dim=1,
        num_layer=args.num_layer,
    )
    model.apply(init_weights)
    return model.to(dtype=dtype, device=device)


def make_tensors(args, dtype, device):
    res, b_left, _, b_upper, b_lower = get_data(
        [0, 2 * np.pi],
        [0, 1],
        args.grid_size,
        args.grid_size,
    )
    res_test, _, _, _, _ = get_data(
        [0, 2 * np.pi],
        [0, 1],
        args.test_grid_size,
        args.test_grid_size,
    )

    def tensor(value, requires_grad=True):
        return torch.tensor(value, dtype=dtype, requires_grad=requires_grad, device=device)

    train = {
        "res": tensor(res),
        "left": tensor(b_left),
        "upper": tensor(b_upper),
        "lower": tensor(b_lower),
    }
    test = {
        "res": tensor(res_test, requires_grad=False),
        "res_np": res_test,
    }
    return train, test


def split_xy(points):
    return points[..., 0:1], points[..., 1:2]


def exact_solution_np(points, beta):
    return np.sin(points[:, 0] - beta * points[:, 1])


def loss_terms(model, train, beta, create_graph=True):
    x_res, t_res = split_xy(train["res"])
    x_left, t_left = split_xy(train["left"])
    x_upper, t_upper = split_xy(train["upper"])
    x_lower, t_lower = split_xy(train["lower"])

    pred_res = model(x_res, t_res)
    pred_left = model(x_left, t_left)
    pred_upper = model(x_upper, t_upper)
    pred_lower = model(x_lower, t_lower)

    u_x = torch.autograd.grad(
        pred_res,
        x_res,
        grad_outputs=torch.ones_like(pred_res),
        retain_graph=True,
        create_graph=create_graph,
    )[0]
    u_t = torch.autograd.grad(
        pred_res,
        t_res,
        grad_outputs=torch.ones_like(pred_res),
        retain_graph=True,
        create_graph=create_graph,
    )[0]

    loss_res = torch.mean((u_t + beta * u_x) ** 2)
    loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
    loss_ic = torch.mean((pred_left[:, 0] - torch.sin(x_left[:, 0])) ** 2)
    return {"res": loss_res, "bc": loss_bc, "ic": loss_ic}


def total_loss(terms):
    return terms["res"] + terms["bc"] + terms["ic"]


def flatten_params(params):
    leaves = [p.detach().reshape(-1) for p in params]
    if not leaves:
        return torch.empty(0)
    return torch.cat(leaves)


def full_grad_norm(params):
    grads = [p.grad.detach().reshape(-1) for p in params if p.grad is not None]
    if not grads:
        return math.nan
    return torch.linalg.norm(torch.cat(grads)).item()


def weight_norm(params):
    return torch.linalg.norm(flatten_params(params)).item()


def safe_float(value):
    if torch.is_tensor(value):
        value = value.item()
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def zero_like_params(params):
    return [torch.zeros_like(p).reshape(-1) for p in params]


def flattened_grads(loss, params, retain_graph=True):
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    flat_parts = []
    for grad, param in zip(grads, params):
        if grad is None:
            flat_parts.append(torch.zeros_like(param).reshape(-1))
        else:
            flat_parts.append(grad.detach().reshape(-1))
    return torch.cat(flat_parts) if flat_parts else torch.empty(0)


def cosine(a, b, eps=1e-30):
    denom = torch.linalg.norm(a) * torch.linalg.norm(b)
    if denom.item() <= eps:
        return math.nan
    return safe_float(torch.dot(a, b) / denom)


def alignment_score(grad_map, eps=1e-30):
    units = []
    for grad in grad_map.values():
        norm = torch.linalg.norm(grad)
        if norm.item() > eps:
            units.append(grad / norm)
    if not units:
        return math.nan
    mean = torch.stack(units, dim=0).mean(dim=0)
    return safe_float(2.0 * torch.linalg.norm(mean) ** 2 - 1.0)


def diagnostic_metrics(model, train, test, beta, previous_update=None, current_update=None):
    params = [p for p in model.parameters() if p.requires_grad]
    terms = loss_terms(model, train, beta, create_graph=True)
    total = total_loss(terms)

    grad_map = {
        key: flattened_grads(terms[key], params, retain_graph=True)
        for key in LOSS_KEYS
    }
    total_grad = torch.stack(list(grad_map.values()), dim=0).sum(dim=0)

    with torch.no_grad():
        x_test, t_test = split_xy(test["res"])
        pred = model(x_test, t_test).detach().cpu().numpy().reshape(-1)
    exact = exact_solution_np(test["res_np"], beta)
    err = pred - exact
    rel_l1 = np.sum(np.abs(err)) / np.sum(np.abs(exact))
    rel_l2 = np.sqrt(np.sum(err**2) / np.sum(exact**2))

    metrics = {
        "loss_res": safe_float(terms["res"]),
        "loss_bc": safe_float(terms["bc"]),
        "loss_ic": safe_float(terms["ic"]),
        "total_loss": safe_float(total),
        "relative_l1": float(rel_l1),
        "relative_l2": float(rel_l2),
        "relative_rmse": float(rel_l2),
        "grad_alignment_intra": alignment_score(grad_map),
        "weight_norm": weight_norm(params),
        "full_grad_norm": safe_float(torch.linalg.norm(total_grad)),
    }

    for key, grad in grad_map.items():
        metrics[f"{key}_grad_norm"] = safe_float(torch.linalg.norm(grad))

    for left, right in (("res", "bc"), ("res", "ic"), ("bc", "ic")):
        metrics[f"grad_cos/{left}__{right}"] = cosine(grad_map[left], grad_map[right])

    if previous_update is not None and current_update is not None:
        metrics["inter_step_update_cosine"] = cosine(current_update, previous_update)
    else:
        metrics["inter_step_update_cosine"] = math.nan

    return metrics, pred.reshape(test_grid_shape(test)), exact.reshape(test_grid_shape(test))


def test_grid_shape(test):
    n = int(round(math.sqrt(test["res_np"].shape[0])))
    return n, n


def make_optimizer(args, model):
    lr = args.lr
    if args.optimizer == "lbfgs":
        return InstrumentedLBFGS(
            model.parameters(),
            lr=args.lbfgs_lr if lr is None else lr,
            max_iter=args.lbfgs_max_iter,
            history_size=args.lbfgs_history_size,
            line_search_fn="strong_wolfe",
            tolerance_grad=args.tolerance_grad,
            tolerance_change=args.tolerance_change,
        )
    if args.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=args.adam_lr if lr is None else lr,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    return SOAP(
        model.parameters(),
        lr=args.soap_lr if lr is None else lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        precondition_frequency=2,
    )


def unique_run_dir(args):
    base = Path(args.outdir)
    tc = f"_tc{args.tolerance_change:.0e}" if args.optimizer == "lbfgs" else ""
    name = (
        f"convection_beta{args.beta}_{args.precision}_{args.optimizer}"
        f"_seed{args.seed}{tc}"
    )
    run_dir = base / name
    if not run_dir.exists():
        return run_dir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base / f"{name}_{stamp}"


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def json_safe(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def append_metric(csv_writer, jsonl_file, row):
    csv_writer.writerow(row)
    jsonl_file.write(json.dumps({key: json_safe(value) for key, value in row.items()}) + "\n")
    jsonl_file.flush()


def plot_final(run_dir, pred, exact, beta):
    err = pred - exact
    extent = [0, 2 * np.pi, 1, 0]
    for name, data, cmap in (
        ("pred", pred, "viridis"),
        ("exact", exact, "viridis"),
        ("error", err, "coolwarm"),
    ):
        plt.figure(figsize=(4, 3))
        plt.imshow(data, extent=extent, aspect="auto", cmap=cmap)
        plt.xlabel("x")
        plt.ylabel("t")
        plt.title(f"Convection beta={beta} {name}")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(run_dir / f"{name}.png", dpi=160)
        plt.close()


def train(args):
    if args.steps < 1:
        raise ValueError("--steps must be at least 1.")
    if args.log_every < 1:
        raise ValueError("--log-every must be at least 1.")

    device = resolve_device(args.device)
    dtype = dtype_for_precision(args.precision)
    set_seed(args.seed, device)

    train_tensors, test_tensors = make_tensors(args, dtype, device)
    model = build_model(args, dtype, device)
    optimizer = make_optimizer(args, model)
    params = [p for p in model.parameters() if p.requires_grad]
    run_dir = unique_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=False)

    config = vars(args).copy()
    config.update(
        {
            "device_resolved": str(device),
            "dtype": str(dtype),
            "n_params": get_n_params(model),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
    )
    write_json(run_dir / "config.json", config)

    fieldnames = [
        "step",
        "loss_res",
        "loss_bc",
        "loss_ic",
        "total_loss",
        "relative_l1",
        "relative_l2",
        "relative_rmse",
        "grad_alignment_intra",
        "inter_step_update_cosine",
        "res_grad_norm",
        "bc_grad_norm",
        "ic_grad_norm",
        "full_grad_norm",
        "weight_norm",
        "grad_cos/res__bc",
        "grad_cos/res__ic",
        "grad_cos/bc__ic",
        "lbfgs_closure_calls",
        "lbfgs_inner_iterations",
        "lbfgs_func_evals",
        "lbfgs_final_loss",
        "lbfgs_grad_norm",
        "lbfgs_update_norm",
        "lbfgs_stop_reason",
        "lbfgs_first_loss",
        "lbfgs_last_closure_loss",
    ]

    previous_update = None
    final_pred = None
    final_exact = None
    row = None
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as csv_file:
        with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as jsonl_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            for step in range(args.steps):
                params_before = flatten_params(params).detach()

                if args.optimizer == "lbfgs":
                    def closure():
                        optimizer.zero_grad(set_to_none=True)
                        terms = loss_terms(model, train_tensors, args.beta, create_graph=True)
                        loss = total_loss(terms)
                        loss.backward()
                        return loss

                    optimizer.step(closure)
                    opt_diag = optimizer.last_diagnostics
                else:
                    optimizer.zero_grad(set_to_none=True)
                    terms = loss_terms(model, train_tensors, args.beta, create_graph=True)
                    loss = total_loss(terms)
                    loss.backward()
                    optimizer.step()
                    opt_diag = {}

                update = flatten_params(params).detach() - params_before

                if step == 0 or (step + 1) % args.log_every == 0 or step == args.steps - 1:
                    metrics, final_pred, final_exact = diagnostic_metrics(
                        model,
                        train_tensors,
                        test_tensors,
                        args.beta,
                        previous_update=previous_update,
                        current_update=update,
                    )
                    row = {"step": step + 1}
                    row.update(metrics)
                    row.update({key: opt_diag.get(key, math.nan) for key in fieldnames if key.startswith("lbfgs_")})
                    append_metric(writer, jsonl_file, row)
                    print(
                        f"step={step + 1} loss={row['total_loss']:.6g} "
                        f"rel_l2={row['relative_l2']:.6g} "
                        f"align={row['grad_alignment_intra']:.6g}"
                    )
                previous_update = update.detach()

    summary = {
        "run_dir": str(run_dir),
        "beta": args.beta,
        "precision": args.precision,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "steps": args.steps,
        "grid_size": args.grid_size,
        "test_grid_size": args.test_grid_size,
        "final_relative_l1": float(row["relative_l1"]),
        "final_relative_l2": float(row["relative_l2"]),
        "final_relative_rmse": float(row["relative_rmse"]),
        "final_total_loss": float(row["total_loss"]),
        "final_grad_alignment_intra": float(row["grad_alignment_intra"]),
    }
    write_json(run_dir / "summary.json", summary)
    if final_pred is not None and final_exact is not None:
        np.savez(run_dir / "final_predictions.npz", pred=final_pred, exact=final_exact)
        plot_final(run_dir, final_pred, final_exact, args.beta)
    torch.save(model.state_dict(), run_dir / "model.pt")
    return summary


def main():
    args = parse_args()
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
