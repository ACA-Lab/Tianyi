# LTX-2.3 MLX FP16 on MLU590

This text-to-video workflow starts at 512 × 288 with eight Euler ancestral
CFG++ steps. The spatial upsampler doubles the resolution before LCM refinement.
The output contains 49 frames at 1024 × 576 and 24 fps.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and [A100 noise tables](../chronoedit_14b/README.md#inference).
On the first run the shared packer downloads the
[MLX checkpoint](https://huggingface.co/gajesh/LTX-2.3-mlx-fp16/tree/b58b3365a071cde418b8428b64eef442152767ff)
and repacks the FP16 weights for ComfyUI. Allow about 140 GB in `HF_HOME`
for the download and the packed files.

```bash
tianyi/platforms/MLU_590/ltx23_mlx_fp16_cuda/run.sh \
  --prompt "A boat crossing a quiet lake at sunrise" \
  --seed 42 --output /outputs/boat.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip per
prompt on the MLU with seeds 42–56. The CPU scorer reports the mean of the
16 dimension scores. The mean was **0.695735** on MLU590 and **0.700134** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_mlx_fp16_cuda
```
