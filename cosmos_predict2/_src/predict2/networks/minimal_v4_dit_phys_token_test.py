import torch
from torch import nn

from cosmos_predict2._src.predict2.networks.minimal_v4_dit import MiniTrainDIT


class CaptureBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.crossattn_shape = None

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        rope_emb_L_1_1_D: torch.Tensor | None = None,
        adaln_lora_B_T_3D: torch.Tensor | None = None,
        extra_per_block_pos_emb: torch.Tensor | None = None,
        kv_cache_cfg=None,
    ) -> torch.Tensor:
        self.crossattn_shape = crossattn_emb.shape
        _ = emb_B_T_D, rope_emb_L_1_1_D, adaln_lora_B_T_3D, extra_per_block_pos_emb, kv_cache_cfg
        return x_B_T_H_W_D


class ZeroFinalLayer(nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.out_channels = out_channels

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        adaln_lora_B_T_3D: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = emb_B_T_D, adaln_lora_B_T_3D
        return torch.zeros(
            *x_B_T_H_W_D.shape[:-1],
            self.out_channels,
            device=x_B_T_H_W_D.device,
            dtype=x_B_T_H_W_D.dtype,
        )


def test_cross_projected_context_is_concat_then_projected():
    model = MiniTrainDIT(
        max_img_h=2,
        max_img_w=2,
        max_frames=1,
        in_channels=4,
        out_channels=4,
        patch_spatial=1,
        patch_temporal=1,
        concat_padding_mask=False,
        model_channels=4,
        num_blocks=0,
        num_heads=1,
        mlp_ratio=1.0,
        atten_backend="torch",
        pos_emb_cls="rope3d",
        crossattn_emb_channels=4,
        use_crossattn_projection=True,
        crossattn_proj_in_channels=6,
        use_adaln_lora=False,
    )

    projection_input = {}

    def _record_projection(_module, args, _output):
        projection_input["shape"] = args[0].shape

    handle = model.crossattn_proj[0].register_forward_hook(_record_projection)

    timesteps = torch.tensor([[10.0]], dtype=torch.float32)
    t5_crossattn_emb = torch.randn(1, 512, 6)
    phys_tokens = torch.randn(1, 64, 6)
    crossattn_emb = torch.cat([t5_crossattn_emb, phys_tokens], dim=1)
    projected = model.crossattn_proj(crossattn_emb)
    handle.remove()

    x_B_T_H_W_D = torch.randn(1, 1, 2, 2, 4)
    emb_B_T_D = model.t_embedder(timesteps)
    capture = CaptureBlock()
    model.blocks = nn.ModuleList([capture])
    capture(
        x_B_T_H_W_D=x_B_T_H_W_D,
        emb_B_T_D=emb_B_T_D,
        crossattn_emb=projected,
    )

    assert projection_input["shape"] == (1, 576, 6)
    assert capture.crossattn_shape == (1, 576, 4)


def test_no_projection_path_keeps_append_after_wrapper():
    model = MiniTrainDIT(
        max_img_h=2,
        max_img_w=2,
        max_frames=1,
        in_channels=4,
        out_channels=4,
        patch_spatial=1,
        patch_temporal=1,
        concat_padding_mask=False,
        model_channels=4,
        num_blocks=0,
        num_heads=1,
        mlp_ratio=1.0,
        atten_backend="torch",
        pos_emb_cls="rope3d",
        crossattn_emb_channels=1024,
        use_crossattn_projection=False,
        use_adaln_lora=False,
    )
    capture = CaptureBlock()
    model.blocks = nn.ModuleList([capture])

    timesteps = torch.tensor([[10.0]], dtype=torch.float32)
    t5_crossattn_emb = torch.randn(1, 2, 1024)
    phys_tokens = torch.randn(1, 64, 1024)
    crossattn_emb = torch.cat([t5_crossattn_emb, phys_tokens], dim=1)
    x_B_T_H_W_D = torch.randn(1, 1, 2, 2, 4)
    emb_B_T_D = model.t_embedder(timesteps)

    capture(
        x_B_T_H_W_D=x_B_T_H_W_D,
        emb_B_T_D=emb_B_T_D,
        crossattn_emb=crossattn_emb,
    )

    assert capture.crossattn_shape == (1, 66, 1024)


def test_resnet_tokens_are_appended_after_crossattn_projection():
    model = MiniTrainDIT(
        max_img_h=2,
        max_img_w=2,
        max_frames=1,
        in_channels=4,
        out_channels=4,
        patch_spatial=1,
        patch_temporal=1,
        concat_padding_mask=False,
        model_channels=4,
        num_blocks=0,
        num_heads=1,
        mlp_ratio=1.0,
        atten_backend="torch",
        pos_emb_cls="rope3d",
        crossattn_emb_channels=4,
        use_crossattn_projection=True,
        crossattn_proj_in_channels=6,
        use_adaln_lora=False,
    )
    capture = CaptureBlock()
    model.blocks = nn.ModuleList([capture])
    model.final_layer = ZeroFinalLayer(out_channels=4)
    projection_input = {}

    def _record_projection(_module, args, _output):
        projection_input["shape"] = args[0].shape

    handle = model.crossattn_proj[0].register_forward_hook(_record_projection)
    try:
        model(
            x_B_C_T_H_W=torch.randn(1, 4, 1, 2, 2),
            timesteps_B_T=torch.tensor([[10.0]], dtype=torch.float32),
            crossattn_emb=torch.randn(1, 2, 6),
            resnet_tokens=torch.randn(1, 64, 4),
        )
    finally:
        handle.remove()

    assert projection_input["shape"] == (1, 2, 6)
    assert capture.crossattn_shape == (1, 66, 4)
