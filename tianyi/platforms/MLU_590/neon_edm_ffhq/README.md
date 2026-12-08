# Neon EDM FFHQ on MLU590

Neon EDM generates 64 × 64 portraits from noise. The launcher downloads the author's sampler from GitHub and the FFHQ checkpoint from Hugging Face. The sampler runs 40 steps. It keeps its float64 state on the host and calls the float32 denoiser on MLU590. [Author implementation](https://github.com/VITA-Group/Neon) · [Checkpoint](https://huggingface.co/sinaalemohammad/Neon)

From the repository root, run the model with the shared MLU590 image.

```bash
tianyi/platforms/MLU_590/neon_edm_ffhq/run.sh --seed 42 --count 1 \
  --output-dir /outputs/neon_edm_ffhq
```

The evaluation generates 63 portraits and computes Clean-FID KID against the 63 Wikimedia event crops used on A100. The score uses 100 subsets of 50 images. [Reference images and protocol](../../../../evaluation/commons_event_portraits/README.md)

```bash
python3 evaluation/commons_event_portraits/evaluate_MLU590.py --model neon_edm_ffhq
```
