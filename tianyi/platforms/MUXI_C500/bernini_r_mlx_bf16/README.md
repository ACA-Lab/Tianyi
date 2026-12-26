# Bernini-R MLX BF16 on MetaX C500

Bernini-R is a text-to-video renderer based on Wan2.2. It uses the published
MLX BF16 experts and text encoder with the FP32 Wan VAE. The first inference
downloads the original files from Hugging Face and arranges the tensors
for the PyTorch renderer in the Torch cache. Both platforms generate
33 frames at 640 × 384 and 16 fps using 20 UniPC steps, flow shift 5 and
the renderer's text-to-video APG guidance.
[Original Bernini-R checkpoint](https://huggingface.co/mlx-community/Bernini-R-bf16/tree/960f9e1c94a44b4b039a7a65f31c5fe75502933b)

Run from the repository root with the shared C500 image.

```sh
bash tianyi/platforms/MUXI_C500/bernini_r_mlx_bf16/run.sh \
  --prompt 'A flock of birds crossing a quiet lake' --seed 42 --output /outputs/bernini.mp4
```

The evaluator uses the same 15 VBench prompts and seeds on both platforms.
The mean across the 16 dimensions was 0.701596 on A100 and 0.673838
on C500. [VBench dataset and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_mlx_bf16
```
