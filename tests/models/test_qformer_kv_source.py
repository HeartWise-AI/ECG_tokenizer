"""kv_source knob — the R1 disentanglement (analysis/research_2026_08/SYNTHESIS.md §1).

Our first time-axis run changed two things at once: the kv POSITIONS became time slices
instead of channels, AND the kv CONTENT became the exact post-quant tensor z instead of
learned embeddings of the code ids. The measured +0.025 therefore belongs to the pair, not
to the axis. `kv_source` makes the second choice independent so all four cells of the 2x2
can be trained and compared.

These tests pin (a) that the default reproduces the historical pairing exactly, so every
existing checkpoint still loads, and (b) that each new cell has the geometry and the
parameters it is supposed to have.
"""

import pytest
import torch
from vector_quantize_pytorch import ResidualVQ

from models.bridge.bridge import ECGQFormerBridge

VOCAB = 32
NCB = 4
L = 16      # channel positions
D = 10      # codebook dim == number of time slices
D_MID = 24


def _make_bridge(**overrides):
    kwargs = dict(
        vocab_size=VOCAB, num_codebooks=NCB, d_mid=D_MID, d_llm=32, d_txt=16,
        num_steps=L, num_query_tokens=4, num_layers=1, num_heads=4, dropout=0.0,
        mix_strategy="concat_linear", token_axis="channel", codebook_dim=D,
    )
    kwargs.update(overrides)
    return ECGQFormerBridge(**kwargs)


def _rvq_and_ids(batch=2, seed=0):
    torch.manual_seed(seed)
    rvq = ResidualVQ(dim=D, num_quantizers=NCB, codebook_size=VOCAB,
                     commitment_weight=0.25, implicit_neural_codebook=False).eval()
    with torch.no_grad():
        _, ids, _ = rvq(torch.randn(batch, L, D))
    return rvq, ids


def test_default_reproduces_the_historical_pairing():
    """Unspecified kv_source must give the exact behaviour checkpoints were trained with."""
    assert _make_bridge(token_axis="channel").kv_source == "discrete"
    assert _make_bridge(token_axis="time").kv_source == "continuous"


def test_invalid_kv_source_rejected():
    with pytest.raises(ValueError, match="kv_source"):
        _make_bridge(kv_source="latent")


@pytest.mark.parametrize("axis,source,n_kv", [
    ("channel", "discrete", L), ("channel", "continuous", L),
    ("time", "discrete", D), ("time", "continuous", D),
])
def test_all_four_cells_run_and_have_the_right_kv_length(axis, source, n_kv):
    bridge = _make_bridge(token_axis=axis, kv_source=source).eval()
    rvq, ids = _rvq_and_ids(batch=3, seed=1)
    if source == "continuous":
        bridge.attach_quantizer(rvq)
    mixed, valid = bridge._embed_and_fuse(ids)
    assert mixed.shape == (3, n_kv, D_MID)
    assert valid.shape == (3, n_kv)
    prefix, vec = bridge(ids)
    assert prefix.shape == (3, 4, 32) and vec.shape == (3, 16)


def test_new_cells_carry_their_own_parameters():
    disc_time = _make_bridge(token_axis="time", kv_source="discrete")
    keys = disc_time.state_dict().keys()
    assert any(k.startswith("time_embed_tables.") for k in keys)
    # it reaches the time axis by transpose, so it shares time_proj and needs no quantizer
    assert any(k.startswith("time_proj.") for k in keys)
    assert disc_time.time_embed_tables[0].embedding_dim == D

    cont_chan = _make_bridge(token_axis="channel", kv_source="continuous")
    ckeys = cont_chan.state_dict().keys()
    assert any(k.startswith("chan_proj.") for k in ckeys)
    # channel+continuous fuses nothing — z is already one vector per channel
    assert not any(k.startswith(("mix_gate.", "mix_proj.")) for k in ckeys)


def test_channel_continuous_kv_is_z_projected_identically():
    """Identity init ⇒ pre-norm kv == z zero-padded to d_mid, +PE, with no transpose."""
    bridge = _make_bridge(token_axis="channel", kv_source="continuous").eval()
    rvq, ids = _rvq_and_ids(seed=2)
    bridge.attach_quantizer(rvq)
    with torch.no_grad():
        z = rvq.get_output_from_indices(ids)                  # (B, L, D) — already channel-major
    projected = bridge.chan_proj(z)
    assert torch.allclose(projected[..., :D], z, atol=1e-5)
    assert torch.allclose(projected[..., D:], torch.zeros(z.size(0), L, D_MID - D), atol=1e-6)

    pe = bridge._time_pe(L, D_MID, projected.device, projected.dtype)
    mixed, valid = bridge._embed_and_fuse(ids)
    assert torch.allclose(mixed, bridge.input_norm(projected + pe), atol=1e-5)
    assert valid.all()


def test_time_discrete_uses_no_quantizer_and_learns_its_tables():
    bridge = _make_bridge(token_axis="time", kv_source="discrete").train()
    _, ids = _rvq_and_ids(seed=3)
    with pytest.raises(RuntimeError, match="kv_source='continuous'"):
        bridge.attach_quantizer(_rvq_and_ids()[0])
    prefix, _ = bridge(ids)          # no attach_quantizer needed — that is the point
    prefix.sum().backward()
    assert bridge.time_embed_tables[0].weight.grad.abs().sum() > 0


def test_the_two_time_cells_differ():
    """Same axis, same ids — if these matched, the axis/content split would be vacuous."""
    _, ids = _rvq_and_ids(seed=4)
    rvq, _ = _rvq_and_ids(seed=4)
    cont = _make_bridge(token_axis="time", kv_source="continuous").eval()
    cont.attach_quantizer(rvq)
    disc = _make_bridge(token_axis="time", kv_source="discrete").eval()
    a, _ = cont._embed_and_fuse(ids)
    b, _ = disc._embed_and_fuse(ids)
    assert a.shape == b.shape
    assert not torch.allclose(a, b, atol=1e-3)


@pytest.mark.parametrize("keep", [NCB, 2, 1])   # NCB is full depth for this fixture's RVQ
def test_continuous_kv_accepts_fewer_codebooks_than_the_quantizer_has(keep):
    """num_codebooks_kept < num_quantizers must still rebuild z.

    Regression: the config-truncated case reached the quantizer with a short ids tensor and
    tripped the library's `quantize dropout must be greater than 0` assert, which only the
    env-var depth path had been masking for. A depth-2 bridge could not train at all.
    """
    rvq, ids8 = _rvq_and_ids(seed=7)
    bridge = _make_bridge(token_axis="time", kv_source="continuous",
                          num_codebooks=keep).eval()
    bridge.attach_quantizer(rvq)
    z = bridge._rebuild_z(ids8[..., :keep].clamp_min(0))
    assert z.shape == (ids8.size(0), L, D)
    prefix, vec = bridge(ids8[..., :keep])
    assert prefix.shape == (ids8.size(0), 4, 32)
    # the guard must be put back exactly as found, or later full-depth calls change behaviour
    assert rvq.quantize_dropout is False


def test_full_depth_rebuild_is_unchanged_by_the_truncation_fix():
    """Guard the common path: at full depth the rebuild must still equal the quantizer's z."""
    rvq, ids = _rvq_and_ids(seed=8)
    bridge = _make_bridge(token_axis="time", kv_source="continuous").eval()
    bridge.attach_quantizer(rvq)
    with torch.no_grad():
        expected = rvq.get_output_from_indices(ids)
    assert torch.allclose(bridge._rebuild_z(ids), expected, atol=1e-5)
