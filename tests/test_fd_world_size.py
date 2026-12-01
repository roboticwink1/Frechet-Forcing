"""The FD loss gradient depends only on the global batch, not on how it is split over ranks.

Each rank differentiates ``W * FD / sg(FD)`` through its local features only, and gradients
are then averaged over ranks. The factor ``W`` undoes the averaging, so 2 ranks x 2 clips,
4 ranks x 1 clip and 1 rank x 4 clips give the same parameter gradient.
"""

import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from miniworld.posttrain.fd_loss import MomentEMA, frechet_distance, gather_features, psd_sqrt, world_size

DIM, CLIPS = 6, 4


def _grad(rank: int, world: int, port: int, out):
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    weight = torch.randn(DIM, DIM, dtype=torch.float64, requires_grad=True)
    inputs = torch.randn(CLIPS, 5, DIM, dtype=torch.float64)
    mu_ref = torch.randn(DIM, dtype=torch.float64)
    a = torch.randn(DIM, DIM, dtype=torch.float64)
    sigma_ref = a @ a.T / DIM + torch.eye(DIM, dtype=torch.float64)
    ema = MomentEMA(dim=DIM, beta=0.5)
    ema.warm_start(torch.randn(64, DIM, dtype=torch.float64))

    per = CLIPS // world
    local = (inputs[rank * per : (rank + 1) * per] @ weight).reshape(-1, DIM)
    feats = gather_features(local)
    mu, sigma = ema.stats(feats)
    fd = frechet_distance(mu, sigma, mu_ref, sigma_ref, psd_sqrt(sigma_ref))
    (world_size() * fd / (fd.detach() + 0.01)).backward()
    grad = weight.grad.clone()
    if world > 1:
        dist.all_reduce(grad)
        grad /= world
        dist.destroy_process_group()
    if rank == 0:
        out.put(grad)


def _run(world: int, port: int) -> torch.Tensor:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_grad, args=(r, world, port, q)) for r in range(world)]
    for p in procs:
        p.start()
    g = q.get()
    for p in procs:
        p.join()
    return g


def test_fd_gradient_is_invariant_to_rank_split():
    g1 = _run(1, 29701)
    g2 = _run(2, 29702)
    g4 = _run(4, 29704)
    assert torch.allclose(g1, g2, rtol=1e-8, atol=1e-10)
    assert torch.allclose(g1, g4, rtol=1e-8, atol=1e-10)
