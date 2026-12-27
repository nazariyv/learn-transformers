"""Small reproducible training loops shared by the Stage 3 experiments."""

import math
from time import perf_counter

import torch

if __package__:
    from stage3.dit_layers import bridge, flow_loss, hide_labels
else:
    from dit_layers import bridge, flow_loss, hide_labels


def pixel_objective(model, x, labels, z, t, draws):
    state, target = bridge(z, x, t)
    return flow_loss(model(state, t), target)


def conditional_objective(model, x, labels, z, t, draws):
    state, target = bridge(z, x, t)
    shown = hide_labels(labels, draws)
    return flow_loss(model(state, t, shown), target)


def fit_field(model, objective, train, valid, steps, *, batch=64, lr=1e-3, seed=27):
    """Use CPU datasets, distinct generators for training and fixed validation pairs."""
    if steps < 1:
        raise ValueError("Use a positive number of training steps.")
    destination = next(model.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = min(100, steps // 10)
    start = perf_counter()
    history = []

    def example(data, generator):
        images, labels = data
        i = torch.randint(len(images), (batch,), generator=generator)
        x = images[i]
        noise = torch.randn(x.shape, generator=generator)
        times = torch.rand(batch, generator=generator)
        draws = torch.rand(batch, generator=generator)
        return tuple(v.to(destination) for v in (x, labels[i], noise, times, draws))

    @torch.no_grad()
    def measure(step):
        model.eval()
        fixed = torch.Generator().manual_seed(seed + 1)
        losses = [objective(model, *example(valid, fixed)) for _ in range(4)]
        loss = torch.stack(losses).mean().item()
        if not math.isfinite(loss):
            raise ValueError(
                "Loss became non-finite. Check time scaling and the learning rate."
            )
        history.append((step, loss))
        print(
            f"{step:5d} steps   held-out MSE {loss:.4f}    {perf_counter() - start:.1f}s"
        )
        model.train()

    measure(0)
    for i in range(steps):
        if i < warm:
            factor = (i + 1) / warm
        else:
            progress = (i - warm) / (steps - warm)
            factor = 0.55 + 0.45 * math.cos(math.pi * progress)
        for group in optimizer.param_groups:
            group["lr"] = factor * lr
        loss = objective(model, *example(train, rng))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (i + 1) % max(1, steps // 4) == 0 or i + 1 == steps:
            measure(i + 1)
    model.eval()
    return history


def fit_vae(model, objective, train, valid, steps, *, batch=64, seed=27):
    """Use the learner's per-image VAE objective, monitor held-out reconstructions."""
    rng = torch.Generator().manual_seed(seed)
    destination = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    images = train[0]
    validation = valid[0][:128].to(destination)
    history = []

    @torch.no_grad()
    def measure(step):
        model.eval()
        mean, _ = model.encode(validation)
        mse = (model.decode(mean) - validation).square().mean().item()
        history.append((step, mse))
        print(f"{step:5d} steps   validation reconstruction MSE {mse:.4f}")
        model.train()

    measure(0)
    for i in range(steps):
        index = torch.randint(len(images), (batch,), generator=rng)
        x = images[index].to(destination)
        loss = objective(model, x)
        if not torch.isfinite(loss):
            raise ValueError(
                "Non-finite VAE loss. Check the log variance and loss reductions."
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        if (i + 1) % max(1, steps // 4) == 0 or i + 1 == steps:
            measure(i + 1)
    model.eval()
    return history


@torch.no_grad()
def cache_means(model, data, batch=256):
    """Freeze the representation during transformer training. Keep the cache on CPU."""
    images, labels = data
    device = next(model.parameters()).device
    model.eval()
    chunks = [model.encode(x.to(device))[0].cpu() for x in images.split(batch)]
    return torch.cat(chunks), labels


def fit_reader(train, valid, *, steps=800, seed=81):
    """A small CPU digit classifier used only to inspect completed samples."""
    from torch import nn

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        images, labels = train
        images = (images + 1) / 2
        reader = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)
        )
        optimizer = torch.optim.AdamW(reader.parameters(), lr=0.003)
        for _ in range(steps):
            index = torch.randint(len(images), (128,))
            loss = nn.functional.cross_entropy(reader(images[index]), labels[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    reader.eval()
    with torch.no_grad():
        guessed = reader((valid[0] + 1) / 2).argmax(dim=1)
        print(f"Reader on held-out digits   {(guessed == valid[1]).float().mean():.1%}")
    return reader
