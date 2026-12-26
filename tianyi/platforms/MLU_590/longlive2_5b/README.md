# LongLive 2.0 5B (M000565)

[LongLive 2.0](https://github.com/NVlabs/LongLive) generates video in blocks. This example uses the full BF16 generator and the Wan 2.2 text encoder and VAE. Like the [A100 example](../../../models/longlive2_5b/README.md), it samples one block of eight latent frames in four denoising steps. The resulting MP4 has 29 frames at 1280 × 704 and 24 fps.

## Inference

Use the shared MLU image with Cambricon FlashAttention 2.7.4 and run from the repository root. The first run downloads the [generator from Hugging Face](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B) and the [Wan components from ModelScope](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B). The text encoder and generator move back to CPU memory after use so the VAE can decode on MLU590.

```bash
bash tianyi/platforms/MLU_590/longlive2_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/longlive2-5b.mp4
```

## Evaluation

VBench uses 15 prompts with seeds 42 through 56. The three CLIP metrics run on MLU590 and the other 13 run on CPU. The mean across all 16 dimensions was **0.703525** on MLU590 and **0.681615** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model longlive2_5b
```
