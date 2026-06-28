import torch

from cosmos_predict2._src.predict2.models.resnet_token_resampler import (
    ResNetTokenResampler,
)
from cosmos_predict2._src.predict2.text_encoders.resnet_token_encoder import (
    ResNetTokenEncoder,
    ResNetTokenEncoderConfig,
)


def _small_resampler(zero_init_output: bool = False) -> ResNetTokenResampler:
    return ResNetTokenResampler(
        num_latents=4,
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        mlp_ratio=2,
        zero_init_output=zero_init_output,
    )


def test_resnet_token_resampler_accepts_visual_tokens():
    resampler = _small_resampler()
    visual_tokens = torch.randn(2, 9, 32)

    output = resampler(visual_tokens)

    assert output.shape == (2, 4, 32)


def test_resnet_token_resampler_zero_init_output_produces_zero_tokens():
    resampler = _small_resampler(zero_init_output=True)
    visual_tokens = torch.randn(2, 9, 32)

    output = resampler(visual_tokens)

    assert output.shape == (2, 4, 32)
    assert torch.count_nonzero(output) == 0
    assert torch.count_nonzero(resampler.output_proj.weight) == 0
    assert torch.count_nonzero(resampler.output_proj.bias) == 0


def test_resnet18_layer4_two_block_tokens_have_projected_context_width():
    encoder = ResNetTokenEncoder(
        ResNetTokenEncoderConfig(
            resnet_weights=None,
            sam3_preprocess=False,
            image_size=512,
        ),
        device="cpu",
    )
    image = torch.randn(1, 3, 512, 512)

    tokens = encoder._extract_layer4_tokens(image)

    assert tokens.shape == (1, 16 * 16, 1024)
    assert all(not param.requires_grad for param in encoder.model.parameters())
