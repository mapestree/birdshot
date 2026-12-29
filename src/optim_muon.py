"""Muon optimizer — MomentUm Orthogonalized via Newton-Schulz.

Adapted from ~/dev/diffusion-nanochat/optim_muon.py with Birdshot Engram exclusions
(Engram sparse table is always routed to SparseAdam; 1D/scalar/embedding/lm_head params
to AdamW; 2D transformer block weights to Muon).
"""

from __future__ import annotations

import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration approximating the orthogonal polar factor of G."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    if X.size(-2) > X.size(-1):
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D transformer weight matrices."""

    def __init__(
        self,
        params,
        lr: float = 2e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise RuntimeError(
                        f"Muon only accepts 2D params; got shape {tuple(g.shape)}."
                    )

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]

                buf.lerp_(g, 1.0 - momentum)
                update = g.add(buf, alpha=momentum) if nesterov else buf
                update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                update.mul_(max(1.0, g.size(-2) / g.size(-1)) ** 0.5)

                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)

        return loss


def split_params_for_optimizers(
    model: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Partition model parameters into (muon_params, adamw_decay_params, adamw_nodecay_params, engram_sparse_params).

    - engram_sparse_params: `engram.table.weight` (trained via SparseAdam)
    - muon_params: 2D weight matrices in transformer blocks & Engram injectors (excluding tok_emb / lm_head)
    - adamw_decay_params: 2D tok_emb / lm_head weights
    - adamw_nodecay_params: 1D/scalar norms, convs, loop scalars, table_scales, biases
    """
    muon_params: list[torch.nn.Parameter] = []
    adamw_decay: list[torch.nn.Parameter] = []
    adamw_nodecay: list[torch.nn.Parameter] = []
    engram_sparse: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "engram.table.weight":
            engram_sparse.append(p)
        elif p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name:
            muon_params.append(p)
        elif p.ndim >= 2:
            adamw_decay.append(p)
        else:
            adamw_nodecay.append(p)

    return muon_params, adamw_decay, adamw_nodecay, engram_sparse
