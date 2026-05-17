"""PyTorch SOAP optimizer for the Convection case study.

Adapted from the official SOAP implementation:
https://github.com/nikhilvyas/SOAP/blob/main/soap.py

This local copy keeps the public optimizer behavior used in the paper code path
while trimming options that are only relevant to convolutional/high-rank tensors.
The Convection case study uses vanilla MLP parameters, so 1D biases and 2D
weights are the relevant tensor shapes.
"""

from itertools import chain

import torch
import torch.optim as optim


class SOAP(optim.Optimizer):
    def __init__(
        self,
        params,
        lr=3e-3,
        betas=(0.95, 0.95),
        shampoo_beta=-1,
        eps=1e-8,
        weight_decay=0.01,
        precondition_frequency=10,
        max_precond_dim=10000,
        precondition_1d=False,
        normalize_grads=False,
        correct_bias=True,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "shampoo_beta": shampoo_beta,
            "eps": eps,
            "weight_decay": weight_decay,
            "precondition_frequency": precondition_frequency,
            "max_precond_dim": max_precond_dim,
            "precondition_1d": precondition_1d,
            "normalize_grads": normalize_grads,
            "correct_bias": correct_bias,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if "step" not in state:
                    state["step"] = 0

                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                if "Q" not in state:
                    self.init_preconditioner(
                        grad,
                        state,
                        precondition_frequency=group["precondition_frequency"],
                        precondition_1d=group["precondition_1d"],
                        shampoo_beta=(
                            group["shampoo_beta"]
                            if group["shampoo_beta"] >= 0
                            else group["betas"][1]
                        ),
                        max_precond_dim=group["max_precond_dim"],
                    )
                    self.update_preconditioner(
                        grad,
                        state,
                        max_precond_dim=group["max_precond_dim"],
                        precondition_1d=group["precondition_1d"],
                    )
                    continue

                grad_projected = self.project(grad, state)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                beta1, beta2 = group["betas"]
                state["step"] += 1

                exp_avg.mul_(beta1).add_(grad_projected, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).add_(grad_projected.square(), alpha=1.0 - beta2)

                denom = exp_avg_sq.sqrt().add_(group["eps"])
                step_size = group["lr"]
                if group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * (bias_correction2**0.5) / bias_correction1

                norm_grad = self.project_back(exp_avg / denom, state)
                if group["normalize_grads"]:
                    norm_grad = norm_grad / (1e-30 + torch.mean(norm_grad**2) ** 0.5)

                p.add_(norm_grad, alpha=-step_size)

                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=-group["lr"] * group["weight_decay"])

                self.update_preconditioner(
                    grad,
                    state,
                    max_precond_dim=group["max_precond_dim"],
                    precondition_1d=group["precondition_1d"],
                )

        return loss

    def init_preconditioner(
        self,
        grad,
        state,
        precondition_frequency=10,
        shampoo_beta=0.95,
        max_precond_dim=10000,
        precondition_1d=False,
    ):
        state["GG"] = []
        if grad.dim() == 1:
            if not precondition_1d or grad.shape[0] > max_precond_dim:
                state["GG"].append([])
            else:
                state["GG"].append(torch.zeros(grad.shape[0], grad.shape[0], device=grad.device))
        else:
            for sh in grad.shape:
                if sh > max_precond_dim:
                    state["GG"].append([])
                else:
                    state["GG"].append(torch.zeros(sh, sh, device=grad.device))

        state["Q"] = None
        state["precondition_frequency"] = precondition_frequency
        state["shampoo_beta"] = shampoo_beta

    def project(self, grad, state):
        for mat in state["Q"]:
            if len(mat) > 0:
                grad = torch.tensordot(grad, mat, dims=[[0], [0]])
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        return grad

    def project_back(self, grad, state):
        for mat in state["Q"]:
            if len(mat) > 0:
                grad = torch.tensordot(grad, mat, dims=[[0], [1]])
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        return grad

    def update_preconditioner(self, grad, state, max_precond_dim=10000, precondition_1d=False):
        if state["Q"] is not None:
            state["exp_avg"] = self.project_back(state["exp_avg"], state)

        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precond_dim:
                state["GG"][0].lerp_(
                    grad.unsqueeze(1) @ grad.unsqueeze(0),
                    1 - state["shampoo_beta"],
                )
        else:
            for idx, sh in enumerate(grad.shape):
                if sh <= max_precond_dim:
                    outer_product = torch.tensordot(
                        grad,
                        grad,
                        dims=[[*chain(range(idx), range(idx + 1, len(grad.shape)))]] * 2,
                    )
                    state["GG"][idx].lerp_(outer_product, 1 - state["shampoo_beta"])

        if state["Q"] is None:
            state["Q"] = self.get_orthogonal_matrix(state["GG"])
        if state["step"] > 0 and state["step"] % state["precondition_frequency"] == 0:
            state["Q"] = self.get_orthogonal_matrix_qr(state)

        if state["step"] > 0:
            state["exp_avg"] = self.project(state["exp_avg"], state)

    def get_orthogonal_matrix(self, mat):
        final = []
        for m in mat:
            if len(m) == 0:
                final.append([])
                continue
            original_type = m.data.dtype
            original_device = m.data.device
            eig_input = m.data.float()
            try:
                _, q = torch.linalg.eigh(
                    eig_input + 1e-30 * torch.eye(eig_input.shape[0], device=eig_input.device)
                )
            except RuntimeError:
                eig_input = m.data.to(torch.float64)
                _, q = torch.linalg.eigh(
                    eig_input + 1e-30 * torch.eye(eig_input.shape[0], device=eig_input.device)
                )
            q = torch.flip(q, [1]).to(original_device).type(original_type)
            final.append(q)
        return final

    def get_orthogonal_matrix_qr(self, state):
        final = []
        exp_avg_sq = state["exp_avg_sq"]
        for ind, (m, q) in enumerate(zip(state["GG"], state["Q"])):
            if len(m) == 0:
                final.append([])
                continue
            original_type = m.data.dtype
            original_device = m.data.device
            m_float = m.data.float()
            q_float = q.data.float()
            est_eig = torch.diag(q_float.T @ m_float @ q_float)
            sort_idx = torch.argsort(est_eig, descending=True)
            exp_avg_sq = exp_avg_sq.index_select(ind, sort_idx)
            q_float = q_float[:, sort_idx]
            power_iter = m_float @ q_float
            q_new, _ = torch.linalg.qr(power_iter)
            final.append(q_new.to(original_device).type(original_type))
        state["exp_avg_sq"] = exp_avg_sq
        return final
