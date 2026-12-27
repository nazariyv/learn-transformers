"""Optional Stage 6 demo. Verify three communication patterns on two local CPU workers."""

import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def uneven_gradients(rank):
    """Two copies of the same scalar model, with unequal numbers of targets."""
    y = torch.tensor([1.0]) if rank == 0 else torch.tensor([5.0, 5.0, 5.0])
    layer = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
    model = DistributedDataParallel(layer)
    count = torch.tensor(len(y))
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    result = []
    for use_global_count in (False, True):
        model.zero_grad(set_to_none=True)
        predictions = model(torch.ones(len(y), 1)).flatten()
        losses = (predictions - y).square() / 2
        if use_global_count:
            # DDP itself divides the sum of worker gradients by the worker count.
            loss = dist.get_world_size() * losses.sum() / count
        else:
            loss = losses.mean()
        loss.backward()
        result.append(layer.weight.grad.item())
    torch.testing.assert_close(result, [-3.0, -4.0])
    return result


def sharded_update(rank):
    """One vector per worker. Sum contributions, retain half, then gather updated halves."""
    local_grad = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])[rank]
    shard = torch.empty(2)
    dist.reduce_scatter_tensor(shard, local_grad, op=dist.ReduceOp.SUM)
    # An update of size 0.1 from zero, using the average worker gradient.
    update = -0.1 * shard / dist.get_world_size()
    weights = torch.empty(4)
    dist.all_gather_into_tensor(weights, update)
    torch.testing.assert_close(weights, torch.tensor([-0.55, -1.1, -1.65, -2.2]))
    return weights


def split_layer(rank):
    """Compute half the intermediate features on each worker, then add outputs."""
    x = torch.tensor([[1.0, 2.0], [1.0, -1.0]])
    up = torch.tensor([[1.0, 2.0, -1.0, 1.0], [2.0, 1.0, 0.0, -2.0]])
    down = torch.tensor([[1.0, 2.0], [0.0, 1.0], [1.0, -1.0], [-2.0, 3.0]])
    hidden = torch.relu(x @ up.chunk(2, dim=1)[rank])
    part = hidden @ down.chunk(2, dim=0)[rank]
    dist.all_reduce(part, op=dist.ReduceOp.SUM)
    torch.testing.assert_close(part, torch.relu(x @ up) @ down)
    return part


def worker(rank, uri):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        naive, correct = uneven_gradients(rank)
        weights = sharded_update(rank)
        output = split_layer(rank)
        if rank == 0:
            print("Mean of local means", naive)
            print("Mean over targets", correct)
            print("Gathered weights", weights)
            print("Sum of partial outputs", output)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if not dist.is_gloo_available():
        raise RuntimeError("The optional two-process experiment requires Gloo.")
    if sys.platform.startswith("linux"):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with tempfile.TemporaryDirectory() as folder:
        rendezvous = (Path(folder) / "workers").as_uri()
        mp.spawn(worker, args=(rendezvous,), nprocs=2, join=True)
