# LTX-2.3 MLX FP16 on MetaX C500

LTX-2.3 generates a video with synchronized audio from a text prompt.
The [A100 workflow](../../../models/ltx23_mlx_fp16_cuda/) uses eight Euler
ancestral CFG++ steps at 512 × 288, doubles the latent resolution and
refines it with three LCM steps. The output has 49 frames at 1024 × 576
and 24 fps.

## Inference

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).
The launcher downloads the [MLX FP16 weights](https://huggingface.co/gajesh/LTX-2.3-mlx-fp16/tree/b58b3365a071cde418b8428b64eef442152767ff)
and packs them for ComfyUI. Allow about 140 GB for both copies.
The transformer runs in BF16 on both platforms.

```sh
bash tianyi/platforms/MUXI_C500/ltx23_mlx_fp16_cuda/run.sh \
  --prompt "A boat crossing a quiet lake at sunrise" \
  --seed 42 --output /outputs/ltx23_mlx_fp16.mp4
```

## Evaluation

Use the 15 frozen [VBench prompts](../../../../evaluation/vbench_t2v/README.md)
with seeds 42–56. The CPU scorer averages 16 visual dimensions.
The archived subset scored 0.671653 on C500 and 0.700134 on A100.
Each dimension covers only one or two clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_mlx_fp16_cuda
```
