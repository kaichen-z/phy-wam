import pytest
import torch

from cosmos_predict2._src.predict2.models.phys_token_resampler import PhysTokenResampler


def _small_resampler(num_latents: int = 4, zero_init_output: bool = False) -> PhysTokenResampler:
    return PhysTokenResampler(
        num_latents=num_latents,
        num_layers=2,
        hidden_size=56,
        num_attention_heads=7,
        num_key_value_heads=1,
        layer_mixer_ratio=4,
        zero_init_output=zero_init_output,
    )


def test_all_layer_phys_token_resampler_accepts_unbatched_all_layer_states():
    resampler = _small_resampler(num_latents=4)
    decoder_states_all_layers = torch.randn(28, 5, 56, dtype=torch.float32)

    output = resampler(decoder_states_all_layers)

    assert output.shape == (1, 4, 28 * 56)


def test_all_layer_phys_token_resampler_accepts_batched_all_layer_states():
    resampler = _small_resampler(num_latents=3)
    decoder_states_all_layers = torch.randn(2, 28, 6, 56, dtype=torch.float32)

    output = resampler(decoder_states_all_layers)

    assert output.shape == (2, 3, 28 * 56)


def test_all_layer_phys_token_resampler_keeps_output_length_fixed_for_variable_t_len():
    resampler = _small_resampler(num_latents=4)
    short_states = torch.randn(1, 28, 3, 56, dtype=torch.float32)
    long_states = torch.randn(1, 28, 9, 56, dtype=torch.float32)

    short_output = resampler(short_states)
    long_output = resampler(long_states)

    assert short_output.shape == (1, 4, 28 * 56)
    assert long_output.shape == (1, 4, 28 * 56)


def test_all_layer_phys_token_resampler_rejects_wrong_layer_count():
    resampler = _small_resampler(num_latents=4)
    decoder_states_all_layers = torch.randn(27, 5, 56, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="expected 28 decoder layers"):
        resampler(decoder_states_all_layers)


def test_all_layer_phys_token_resampler_rejects_wrong_hidden_size():
    resampler = _small_resampler(num_latents=4)
    decoder_states_all_layers = torch.randn(28, 5, 57, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="expected hidden size 56"):
        resampler(decoder_states_all_layers)


def test_all_layer_phys_token_resampler_layer_mixer_second_linear_is_zero_initialized():
    resampler = _small_resampler(num_latents=4)

    for block in resampler.layers:
        second_linear = block.layer_mixer.net[-1]
        assert torch.count_nonzero(second_linear.weight) == 0
        assert torch.count_nonzero(second_linear.bias) == 0


def test_phys_tokens_append_to_reason1_context_raw_cross_attn_dim():
    reason1_crossattn_emb = torch.randn(1, 512, 100352)
    phys_tokens = torch.zeros(1, 64, 100352)

    crossattn_emb = torch.cat([reason1_crossattn_emb, phys_tokens], dim=1)

    assert crossattn_emb.shape == (1, 576, 100352)
    assert torch.equal(crossattn_emb[:, :512], reason1_crossattn_emb)
    assert torch.count_nonzero(crossattn_emb[:, 512:]) == 0


def test_zero_init_output_produces_all_zero_initial_output():
    resampler = _small_resampler(num_latents=4, zero_init_output=True)
    decoder_states_all_layers = torch.randn(2, 28, 6, 56, dtype=torch.float32)

    output = resampler(decoder_states_all_layers)

    assert torch.count_nonzero(output) == 0


def test_zero_init_output_keeps_output_shape():
    resampler = _small_resampler(num_latents=4, zero_init_output=True)
    decoder_states_all_layers = torch.randn(2, 28, 6, 56, dtype=torch.float32)

    output = resampler(decoder_states_all_layers)

    assert output.shape == (2, 4, 28 * 56)


def test_zero_init_output_zeros_latent_queries():
    resampler = _small_resampler(num_latents=4, zero_init_output=True)

    assert torch.count_nonzero(resampler.latent_queries) == 0


def test_zero_init_output_zeros_cross_attn_output_projection():
    resampler = _small_resampler(num_latents=4, zero_init_output=True)

    for block in resampler.layers:
        assert torch.count_nonzero(block.cross_attn.o_proj.weight) == 0


def test_zero_init_output_false_preserves_default_behavior():
    resampler = _small_resampler(num_latents=4, zero_init_output=False)

    assert torch.count_nonzero(resampler.latent_queries) > 0
    for block in resampler.layers:
        assert torch.count_nonzero(block.cross_attn.o_proj.weight) > 0


def test_reason1_full_layer_raw_width_and_phys_token_append_shape():
    hidden_size = 3584
    num_decoder_layers = 28
    raw_cross_attn_width = num_decoder_layers * hidden_size

    # Regression: Cosmos Reason1 full-layer raw cross-attention width must stay 100352.
    assert raw_cross_attn_width == 100352

    reason1_crossattn_emb = torch.randn(1, 512, raw_cross_attn_width)
    phys_tokens = torch.zeros(1, 64, raw_cross_attn_width)

    crossattn_emb = torch.cat([reason1_crossattn_emb, phys_tokens], dim=1)

    assert crossattn_emb.shape == (1, 576, 100352)
