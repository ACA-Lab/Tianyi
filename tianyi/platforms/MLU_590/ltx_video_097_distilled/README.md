# LTX-Video 0.9.7 Distilled on MLU590

[LTX-Video 0.9.7 Distilled](https://huggingface.co/Lightricks/LTX-Video-0.9.7-distilled) generates a video from a text prompt. The launcher downloads the BF16 model and [spatial upscaler](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7) from Hugging Face. The [A100 configuration](../../../models/ltx_video_097_distilled/config.json) sets both sampling passes.

## Inference

The time and position embeddings use two shared frequency tables. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4. Make `$HF_HOME/tianyi/a100-sincos` available on the MLU host.

```sh
bash tianyi/platforms/MLU_590/ltx_video_097_distilled/run.sh \
  --prompt "a person swimming in ocean" --seed 42 \
  --output /outputs/ltx_video_097_distilled/sample.mp4
```

The first pass takes seven steps at 448 × 320. After latent upscaling, the second pass runs three of ten steps at 896 × 640 with denoising strength 0.3. The output contains 121 frames at 704 × 512 and 24 fps.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx_video_097_distilled
```

The [VBench runner](../../../../evaluation/vbench_t2v/README.md) generates clips for 15 fixed prompts on one MLU590 with seeds 42–56 and scores them on CPU. The mean across 16 dimensions was **0.702205** on MLU590 and **0.699829** on A100.
