# OpenVid STDiT on MLU590

[OpenVid STDiT-XL/2](https://github.com/NJU-PCALab/OpenVid/tree/215fa7dc8adbc76cb183b4704c463b312181d3d1) generates a 16-frame video from a text prompt. As on A100, the FP32 T5 encoder runs on CPU. The denoiser and VAE run in BF16 on one MLU590.

## Inference

The first run downloads the [STDiT checkpoint](https://huggingface.co/nkp37/OpenVid-1M/tree/93a4247a6f7c9e6b21b24f7b2950ac4c8fc33bda/model_weights), [T5-XXL](https://huggingface.co/google/t5-v1_1-xxl) and [VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema) from Hugging Face. Allow 45 GB for T5 alone. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 with CUDA 12.4 and copy `$HF_HOME/tianyi/a100-sincos/` to the same location on the MLU host.

```bash
bash tianyi/platforms/MLU_590/openvid_stdit/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/openvid.mp4
```

The sampler uses 50 IDDPM steps and guidance 7. Each clip is 512 × 512 at 8 fps. The MLU adapter uses the A100 Philox sequence for the initial latent and every denoising step.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model openvid_stdit
```

The [VBench subset](../../../../evaluation/vbench_t2v/) uses 15 prompts with seeds 42–56. The mean across 16 dimensions was 0.735407 on MLU590 and 0.717671 on A100.
