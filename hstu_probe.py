"""Reproduce cross-candidate influence in a pinned NVIDIA reference attention operator."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence


def pad(values, offsets, max_lengths, padding_value):
    lengths = offsets[0].diff().tolist()
    data = pad_sequence(
        values.split(lengths), batch_first=True, padding_value=padding_value
    )
    return torch.nn.functional.pad(
        data, (0, 0, 0, max_lengths[0] - data.shape[1]), value=padding_value
    )


def pack(data, offsets, total):
    lengths = offsets[0].diff().tolist()
    result = torch.cat([row[:n] for row, n in zip(data, lengths, strict=True)])
    if len(result) != total:
        raise ValueError("Bad offset")
    return result, offsets


def reference(file):
    # Only execute a known source revision. Replace two unavailable layout operators.
    raw = file.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "a0f2465b046c016f8db0af0c7d19a5be1c0c5a20300c1209acd63e8141654aca"
    ):
        raise ValueError("Unexpected NVIDIA source")
    src = raw.decode()
    src = (
        src[: src.index("import fbgemm_gpu")]
        + "import torch\nimport torch.nn.functional as F\n"
        + src[src.index("@torch.fx.wrap") : src.index("@torch.fx.wrap\ndef _get_delta")]
    )
    ns = {
        "layout": SimpleNamespace(jagged_to_padded_dense=pad, dense_to_jagged=pack),
        "__name__": "cpu_reference",
    }
    exec(compile(src.replace("torch.ops.fbgemm.", "layout."), file.name, "exec"), ns)
    return ns["pytorch_hstu_mha"]


def probe(operator, seed):
    torch.manual_seed(seed)
    # History lengths 2 and 4, then two independent candidates per shopper.
    offsets = torch.tensor([0, 4, 10])
    q, k, v = [torch.randn(10, 2, 8, requires_grad=True) for _ in range(3)]

    def run(values, targets):
        return operator(
            6, 8**-0.5, q, k, values, offsets, num_targets=targets, training=False
        )

    targets = torch.tensor([2, 2])
    base = run(v, targets)
    changed = v.detach().clone()
    changed[[2, 8]] += 10

    def delta(a, b):
        return (a - b).abs().max().item()

    blind = run(v, None)
    unmasked = delta(blind[[3, 9]], run(changed, None)[[3, 9]])
    isolated = delta(base[[3, 9]], run(changed, targets)[[3, 9]])
    # Compare batched output to independent, unpadded calls with identical scaling.
    solo = torch.cat(
        [
            operator(
                b - a,
                8**-0.5,
                q[a:b],
                k[a:b],
                v[a:b],
                torch.tensor([0, b - a]),
                num_targets=targets[:1],
                scaling_seqlen=6,
                training=False,
            )
            for a, b in [(0, 4), (4, 10)]
        ]
    )
    error = delta(base, solo)
    grad = torch.autograd.grad(base[[3, 9]].sum(), v)[0]
    cross = grad[[2, 8]].abs().max().item()
    history = grad[[0, 1, 4, 5, 6, 7]].abs().max().item()
    if not (
        unmasked > 1e-6 and isolated == cross == 0 and history > 0 and error < 1e-5
    ):
        raise AssertionError((unmasked, isolated, cross, history, error))
    return dict(
        seed=seed,
        without_target_counts=unmasked,
        with_target_counts=isolated,
        batch_error=error,
        cross_gradient=cross,
        history_gradient=history,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    op = reference(Path(sys.argv[1]))
    rows = [probe(op, i) for i in range(32)]
    Path(__file__).with_name("attention.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    print("32 paired perturbation tests passed", rows[0])
