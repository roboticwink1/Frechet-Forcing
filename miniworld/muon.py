import math
import torch


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int):
    """Newton-Schulz quintic iteration to compute the zeroth power / orthogonalization of ``G``."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)

    X = G.bfloat16()
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.mT
        transposed = True

    if X.numel() == 0:
        return torch.zeros_like(G)

    try:
        norm = X.norm(dim=(-2, -1), keepdim=True)
    except Exception:
        norm = torch.tensor(0.0, device=X.device, dtype=X.dtype)
    X = X / (norm + 1e-7)

    try:
        for _ in range(steps):
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        result = X
    except Exception:
        Xf = G.float()
        if Xf.size(-2) != Xf.size(-1):
            U, _, Vh = torch.linalg.svd(Xf, full_matrices=False)
            result = (U @ Vh).to(G.dtype)
        else:
            A = Xf.double()
            normA = torch.norm(A)
            if normA > 0:
                A = A / normA
            Y = A.clone()
            Z = torch.eye(A.size(-1), device=A.device, dtype=A.dtype)
            for _ in range(max(steps, 6)):
                Y = 0.5 * Y @ (3.0 * Z - Y @ Y)
                Z = 0.5 * (3.0 * Z - Y @ Y) @ Z
            result = (Y * (normA if normA > 0 else 1.0)).to(G.dtype)

    if transposed:
        result = result.mT
    return result.to(G.dtype)


def adjust_lr_for_muon(lr: float, param_shape):
    A, B = param_shape[:2]
    adjusted_ratio = 0.2 * math.sqrt(max(A, B))
    return lr * adjusted_ratio


def muon_update(grad: torch.Tensor, momentum: torch.Tensor, beta=0.95, ns_steps=5, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:
        update = update.view(len(update), -1)
    u = zeropower_via_newtonschulz5(update, steps=ns_steps)
    if update.ndim >= 2:
        shape_scale = max(1, grad.size(-2) / grad.size(-1)) ** 0.5
        u = u * shape_scale
    return u


def adam_update(g, exp_avg, exp_avg_sq, step, betas, eps):
    beta1, beta2 = betas
    exp_avg.lerp_(g, 1 - beta1)
    exp_avg_sq.lerp_(g.square(), 1 - beta2)

    bias_correction1 = 1 - beta1 ** step
    bias_correction2 = 1 - beta2 ** step

    m_hat = exp_avg / (bias_correction1 + 1e-16)
    v_hat = exp_avg_sq / (bias_correction2 + 1e-16)

    return m_hat / (v_hat.sqrt() + eps)


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Muon optimizer for 2D+ weights with auxiliary AdamW for 1D/bias parameters."""

    def __init__(self, param_groups):
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                group["params"] = sorted(group["params"], key=lambda x: x.size(), reverse=True)
                group["lr"] = group.get("lr", 0.02)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0)
                group["ns_steps"] = group.get("ns_steps", 5)
                assert set(group.keys()) == set(["params", "lr", "momentum", "weight_decay", "use_muon", "ns_steps"])
            else:
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", (0.9, 0.95))
                group["eps"] = group.get("eps", 1e-10)
                group["weight_decay"] = group.get("weight_decay", 0)
                assert set(group.keys()) == set(["params", "lr", "betas", "eps", "weight_decay", "use_muon"])
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)

                    g = p.grad
                    g_flat = g.view(g.size(0), -1) if g.ndim > 2 else g

                    if state["momentum_buffer"].shape != g_flat.shape:
                        state["momentum_buffer"] = torch.zeros_like(g_flat)

                    u = muon_update(
                        g_flat,
                        state["momentum_buffer"],
                        beta=group["momentum"],
                        ns_steps=group.get("ns_steps", 5),
                        nesterov=True,
                    )
                    adjusted_lr = adjust_lr_for_muon(group["lr"], p.shape)

                    if group["weight_decay"] and group["weight_decay"] != 0:
                        p.data.mul_(1 - group["lr"] * group["weight_decay"])

                    p.data.add_(u.reshape(p.shape), alpha=-adjusted_lr)
            else:
                for p in group["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    state = self.state[p]
                    if len(state) == 0:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    g = p.grad
                    update = adam_update(
                        g, state["exp_avg"], state["exp_avg_sq"], state["step"],
                        group["betas"], group["eps"],
                    )

                    if group["weight_decay"] and group["weight_decay"] != 0:
                        p.data.mul_(1 - group["lr"] * group["weight_decay"])

                    p.data.add_(update, alpha=-group["lr"])
        return loss


SingleDeviceMuonWithAuxAdam = MuonWithAuxAdam


def get_muon_param_groups(model, weight_decay=0.01, lr=1e-4, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": no_decay, "weight_decay": 0.0, "use_muon": False, "lr": lr, "betas": (0.9, 0.95), "eps": 1e-8},
        {"params": decay, "weight_decay": weight_decay, "use_muon": True, "lr": lr},
    ]
