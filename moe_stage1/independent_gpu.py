"""Independent token/slot oracle: no project routing, layout or FFN helpers."""
import torch

# For normalized random weights and unit-scale inputs used by this regression.
# Includes projection rounding, SwiGLU, routing and K-way merge errors.
TOLERANCES = {torch.float32: (2e-5, 2e-4),
              torch.float16: (4e-3, 1.5e-2),
              torch.bfloat16: (3e-2, 6e-2)}


def oracle(x, router, g, u, d, k, norm=True, logits=None):
    # Independently reproduce the input-precision routing contract, including
    # softmax rounding/tie breaking. FP64 softmax would define a different route.
    logits = x @ router.T if logits is None else logits
    weights, ids = logits.softmax(-1).topk(k, dim=-1)
    if norm:
        weights = weights / weights.sum(-1, keepdim=True)
    weights, ids = weights.detach().cpu().double(), ids.cpu()
    x, router, g, u, d = [v.detach().cpu().double() for v in (x,router,g,u,d)]
    out = torch.zeros_like(x)
    for t in range(len(x)):
        for j in range(k):
            e = int(ids[t,j])
            gate = g[e] @ x[t]
            act = gate * torch.sigmoid(gate) * (u[e] @ x[t])
            out[t] += weights[t,j] * (d[e] @ act)
    return out, ids
