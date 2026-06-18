# PhysToken-Only 模型推理可复现指南

本文档记录了如何对 PhysToken-Only 微调实验所产出的 Distributed Checkpoint (DCP) 权重进行测试与推理的完整复现步骤。

## 1. 实验背景与环境设定
- **模型设定**：实验属于 PhysToken-Only 物理 Token 注入生成实验。
- **运行环境**：推荐在训练用的 Docker 容器（例如 `cosmos`）内执行，以确保 Python 环境和所有底层依赖（如 TransformerEngine 等）的一致性。
- **配置文件**：`predict2_phystoken_only_training_2b_groot_gr1_480`
- **在线条件计算**：推理时不再读取离线缓存。Reason1 文本条件由 caption 在线编码；PhysToken 条件由模型进程内的 PhysX-Omni 编码器在线计算，其图像证据为可恢复的原始视觉输入（图片路径使用原图，视频路径使用实际条件片段的原始首帧）。

## 2. 详细复现步骤

### 2.1 权重格式转换
Cosmos 默认训练产出的为 Distributed Checkpoint (DCP) 格式（包含 `.metadata` 文件和分片张量）。为了支持在单卡上通过单文件加载（例如 `Video2WorldInference`），需要先将其转换为标准的 `.pt` 格式。

> [!WARNING]
> 必须在容器环境内使用对应的系统级 Python (`/usr/bin/python`) 来执行转换，避免使用孤立的 `uv run` 环境，否则会引发 Torch C++ 动态链接库版本不匹配的报错 (如 `_PyThreadState_UncheckedGet` 缺失)。

在容器内执行如下转换命令：
```bash
# 进入容器并转换（注意替换相应的迭代步数 iter_000000230）
cd /workspace
mkdir -p outputs/bench_gr1_92/iter_000000230_pt

/usr/bin/python scripts/convert_distcp_to_pt.py \
    tmp/imaginaire4-output/cosmos_predict_v2p5/phystoken_only/phystoken_only_4gpu_100ep_20260616_160200/checkpoints/iter_000000230/model \
    outputs/bench_gr1_92/iter_000000230_pt
```
*这将在目标文件夹中生成主干 `model.pt` 及其对应的 EMA 权重文件。*

### 2.2 准备推理代码
编写推理验证脚本 `scripts/test_phystoken.py`。在线路径下无需准备任何缓存文件：Reason1 文本条件从 prompt 在线编码，PhysToken 条件由模型进程内编码器从输入视频/图片的原始视觉证据在线计算。

```python
import os
import torch
from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
from diffusers.utils import export_to_video
from pathlib import Path

def main():
    # 1. 环境变量与设备挂载
    os.environ["CUDA_VISIBLE_DEVICES"] = "5" # 选择显存充裕的空闲 GPU
    
    # 【关键】：复用训练时已下载的 HuggingFace 缓存，避免 Tokenizer 因缺少授权 Token 导致下载拦截而报错。
    os.environ["HF_HOME"] = "/workspace/.cache/huggingface"
    
    experiment_name = "predict2_phystoken_only_training_2b_groot_gr1_480"
    ckpt_path = "outputs/bench_gr1_92/iter_000000230_pt/model.pt"
    
    print(f"Loading model from {ckpt_path}...")
    inference = Video2WorldInference(
        experiment_name=experiment_name,
        ckpt_path=ckpt_path,
        s3_credential_path="",
    )
    
    # 2. 执行生成 (双帧视频条件注入；PhysToken 自动从条件片段的原始首帧在线计算)
    print("Generating video...")
    video = inference.generate_vid2world(
        prompt="pick up the object",  # Reason1 文本条件从该 prompt 在线编码
        input_path="datasets/benchmark_train/gr1/videos/1.mp4",
        num_latent_conditional_frames=2, # Fixed Two-Frame Conditioning
        resolution="none", 
    )
    
    # 3. 后处理并导出视频
    out_path = Path("outputs/bench_gr1_92/1.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 将模型输出张量规范化并导出
    vid_uint8 = ((video[0] / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    vid_np = vid_uint8.permute(1, 2, 3, 0).cpu().numpy() # [C, T, H, W] -> [T, H, W, C]
    
    export_to_video(vid_np, str(out_path), fps=16)
    print(f"Video saved to {out_path}")

if __name__ == "__main__":
    main()
```

> [!NOTE]
> PhysToken 推理要求输入具有可恢复的原始视觉来源：图片路径使用原图，视频路径使用实际条件片段的原始首帧。预处理后的张量或纯 text2world（`input_path=None`）输入无法提供原始视觉证据，会在采样前直接报错。

### 2.3 执行推理任务
直接在容器内执行准备好的推理脚本即可。

```bash
docker exec cosmos bash -c "cd /workspace && /usr/bin/python scripts/test_phystoken.py"
```

> [!NOTE]
> 视频生成模型的单卡推理时间长、开销较大。在标准的 RTX 架构单卡上，执行满 36 Steps 的完整生成约需要 **50~55 分钟** （合 ~90 秒/Step）。

## 3. 产物确认
生成流程无报错顺利跑通后，最终验证视频会默认被导出到如下路径，可使用任意视频播放器打开确认效果：
`outputs/bench_gr1_92/1.mp4`
