"""Sparse dictionaries for the last residual stream of the bundled decoder."""

import torch
import torch.nn.functional as F
from torch import nn

from . import runs
from .practice import ROOT, load_weights, save_weights, seeded


def pentagon():
    angles = torch.arange(5) * 2 * torch.pi / 5
    return torch.stack((angles.cos(), angles.sin()), dim=0)


@torch.no_grad()
def hidden(model, ids):
    """Capture the residual immediately before final normalisation."""
    captured = []

    def keep(module, inputs):
        captured.append(inputs[0].detach())

    handle = model.final.register_forward_pre_hook(keep)
    try:
        model(ids)
    finally:
        handle.remove()
    return captured[0]


def logits(model, x):
    return model.readout(model.final(x))


class Dictionary(nn.Module):
    def __init__(self, width=64, features=192, k=8):
        super().__init__()
        self.k = k
        self.center = nn.Parameter(torch.zeros(width))
        self.encoder = nn.Linear(width, features)
        self.atoms = nn.Parameter(F.normalize(torch.randn(features, width), dim=1))
        with torch.no_grad():
            self.encoder.weight.copy_(self.atoms)
            self.encoder.bias.zero_()

    def encode(self, x):
        scores = self.encoder(x - self.center).relu()
        values, ids = scores.topk(self.k, dim=-1)
        return torch.zeros_like(scores).scatter(-1, ids, values)

    def directions(self):
        return F.normalize(self.atoms, dim=-1)

    def forward(self, x):
        return self.center + self.encode(x) @ self.directions()


def reference():
    with seeded():
        model = Dictionary()
    return load_weights(model, runs.TRACES / "dictionary.npz").eval()


def remove(x, z, atoms, j):
    """Remove one component from the real residual, keeping reconstruction error fixed."""
    return x - z[..., j, None] * atoms[j]


def fit(steps=1500):
    model = runs.reference().requires_grad_(False)
    train, val = runs.corpus()
    gen = torch.Generator().manual_seed(17)

    def collect(doc, n):
        ids, _ = runs.batch(doc, gen, size=n)
        return torch.cat([hidden(model, x) for x in ids.split(64)]).flatten(
            0, 1
        ), ids.flatten()

    x, tokens = collect(train, 512)
    test, tv = collect(val, 128)
    with seeded(10):
        sae = Dictionary()
    with torch.no_grad():
        sae.center.copy_(x.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=0.003)
    trace = []
    for i in range(steps):
        batch = x[torch.randint(len(x), (256,), generator=gen)]
        loss = F.mse_loss(sae(batch), batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 150 == 0 or i + 1 == steps:
            with torch.no_grad():
                error = (test - sae(test)).square().sum()
                base = (test - x.mean(0)).square().sum()
                active = sae.encode(test) > 0
                trace.append(
                    {
                        "step": i + 1,
                        "explained": (1 - error / base).item(),
                        "used": active.any(0).sum().item(),
                        "mean_active": active.float().sum(-1).mean().item(),
                    }
                )
    with torch.no_grad():
        colon = runs.ALPHABET.index(":")
        mask = tokens == colon
        code = sae.encode(x)
        feature = (code[mask].mean(0) - code[~mask].mean(0)).argmax().item()
        exercise = intervene(model, sae, test, tv, feature)
    return sae.eval(), trace, exercise


@torch.no_grad()
def intervene(model, sae, x, tokens, feature):
    """Compare to random directions of matched length on the same held-out positions."""
    code = sae.encode(x)
    atoms = sae.directions()
    colon = tokens == runs.ALPHABET.index(":")
    newline = runs.ALPHABET.index("\n")
    random = torch.Generator().manual_seed(37)

    def rate(h):
        return logits(model, h).softmax(-1)[..., newline].mean().item()

    rows = []
    for condition, use in (("colon", colon), ("other", ~colon)):
        a = x[use]
        z = code[use]
        deltas = z[:, feature, None]
        result = {
            "group": condition,
            "positions": len(a),
            "feature": feature,
            "activation": deltas.mean().item(),
            "base": rate(a),
            "removed": rate(remove(a, z, atoms, feature)),
            "reconstructed": rate(sae(a)),
        }
        for i in range(16):
            direction = F.normalize(torch.randn(a.shape[1], generator=random), dim=0)
            result[f"control{i}"] = rate(a - deltas * direction)
        rows.append(result)
    return rows


def study(folder):
    from .boxoffice import write

    folder.mkdir(parents=True, exist_ok=False)
    d, trace, experiment = fit()
    save_weights(d, folder / "dictionary.npz")
    write(trace, folder / "dictionary.csv")
    write(experiment, folder / "intervention.csv")
    print(trace[-1], experiment[0])


if __name__ == "__main__":
    torch.set_num_threads(1)
    study(ROOT / "out" / "features")
