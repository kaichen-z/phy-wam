import torch
from PIL import Image

from cosmos_predict2._src.predict2.text_encoders.resnet_token_encoder import (
    ResNetTokenEncoder,
    ResNetTokenEncoderConfig,
)


class FakeForegroundSegmenter:
    background_color = (0, 0, 0)

    def __init__(self, output):
        self.output = output
        self.calls = []

    def remove_background(
        self,
        image,
        sam3_text_prompts=None,
        confidence_threshold=None,
    ):
        self.calls.append((image, sam3_text_prompts, confidence_threshold))
        return self.output


def _encoder() -> ResNetTokenEncoder:
    return ResNetTokenEncoder(
        ResNetTokenEncoderConfig(
            resnet_weights=None,
            sam3_preprocess=False,
            image_size=512,
            use_legacy_square_resize=True,
        ),
        device="cpu",
    )


def test_resnet_token_encoder_legacy_resize_accepts_batched_chw_tensor():
    encoder = _encoder()
    image = torch.rand(1, 3, 64, 96)

    prepared = encoder._prepare_image(image)

    assert isinstance(prepared, Image.Image)
    assert prepared.mode == "RGB"
    assert prepared.size == (512, 512)


def test_resnet_token_encoder_normalizes_rgb_image_with_imagenet_stats():
    encoder = _encoder()
    image = Image.new("RGB", (512, 512), (128, 128, 128))

    tensor = encoder._pil_to_normalized_tensor(image)

    assert tensor.shape == (1, 3, 512, 512)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"
    assert not torch.allclose(tensor, torch.zeros_like(tensor))


def test_resnet_token_encoder_sam3_no_mask_returns_none():
    encoder = _encoder()
    encoder.foreground_segmenter = FakeForegroundSegmenter(output=None)

    prepared = encoder._prepare_image(
        Image.new("RGB", (64, 64), (255, 0, 0)),
        sam3_text_prompts=[["red cube"]],
        sam3_confidence_threshold=0.2,
    )

    assert prepared is None
    _, prompts, threshold = encoder.foreground_segmenter.calls[0]
    assert prompts == [["red cube"]]
    assert threshold == 0.2


def test_resnet_token_encoder_sam3_background_removed_rgb_is_resized():
    encoder = _encoder()
    segmented = Image.new("RGB", (32, 48), (0, 255, 0))
    encoder.foreground_segmenter = FakeForegroundSegmenter(output=segmented)

    prepared = encoder._prepare_image(
        Image.new("RGB", (64, 64), (255, 0, 0)),
        sam3_text_prompts=[["green object"]],
        sam3_confidence_threshold=0.4,
    )

    assert isinstance(prepared, Image.Image)
    assert prepared.size == (512, 512)
    assert prepared.getpixel((256, 256)) == (0, 255, 0)
    _, prompts, threshold = encoder.foreground_segmenter.calls[0]
    assert prompts == [["green object"]]
    assert threshold == 0.4
