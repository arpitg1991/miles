from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from miles_plugins.models.ergo import ops
from miles_plugins.models.ergo.ops import ErgoExpertOutputNorm


def _norm(num_experts: int, hidden: int) -> ErgoExpertOutputNorm:
    config = SimpleNamespace(num_moe_experts=num_experts, hidden_size=hidden, layernorm_epsilon=1e-6, sequence_parallel=False)
    norm = ErgoExpertOutputNorm(config)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    return norm


def _whole_expert_norm(norm, expert_output, tokens_per_expert, local_expert_indices):
    """The norm on each expert's rows whole: what ErgoExpertOutputNorm computed before it worked in chunks."""
    weights = norm.weight.view(norm.num_experts, -1)[local_expert_indices]
    normed = [
        F.rms_norm(rows.float(), weight.shape, weight, norm.eps).to(rows.dtype)
        for rows, weight in zip(expert_output.split(tokens_per_expert), weights, strict=True)
    ]
    return torch.cat(normed).float()


# a hot expert many chunks long, an empty expert, an expert shorter than a chunk
@pytest.mark.parametrize("tokens_per_expert", [[37, 0, 5, 11], [0, 0, 0, 3], [23, 1, 0, 0]])
def test_chunked_expert_norm_matches_the_whole_expert_norm(monkeypatch, tokens_per_expert):
    monkeypatch.setattr(ops, "_EXPERT_NORM_CHUNK_ROWS", 4)
    torch.manual_seed(0)
    norm, local_expert_indices = _norm(num_experts=8, hidden=16), [5, 1, 6, 2]
    rows = torch.randn(sum(tokens_per_expert), 16, dtype=torch.bfloat16) * 3

    x_chunked = rows.clone().requires_grad_()
    out_chunked = norm(x_chunked, tokens_per_expert, local_expert_indices)
    x_whole = rows.clone().requires_grad_()
    out_whole = _whole_expert_norm(norm, x_whole, tokens_per_expert, local_expert_indices)

    assert out_chunked.dtype == torch.float32
    torch.testing.assert_close(out_chunked, out_whole, rtol=0, atol=0)

    grad_out = torch.randn_like(out_whole)
    (g_x_chunked, g_w_chunked) = torch.autograd.grad(out_chunked, (x_chunked, norm.weight), grad_out)
    (g_x_whole, g_w_whole) = torch.autograd.grad(out_whole, (x_whole, norm.weight), grad_out)
    torch.testing.assert_close(g_x_chunked, g_x_whole, rtol=0, atol=0)
    # the weight gradient sums over a chunk at a time, so only the fp32 summation order differs
    torch.testing.assert_close(g_w_chunked, g_w_whole, rtol=1e-5, atol=1e-5)
    # experts this rank does not hold get no gradient
    held = torch.zeros(8, dtype=torch.bool)
    held[local_expert_indices] = True
    assert g_w_chunked.view(8, -1)[~held].abs().sum() == 0


def test_chunked_expert_norm_refuses_counts_that_do_not_cover_the_rows():
    norm = _norm(num_experts=2, hidden=8)
    with pytest.raises(AssertionError):
        norm(torch.randn(5, 8, dtype=torch.bfloat16), [2, 2], [0, 1])
