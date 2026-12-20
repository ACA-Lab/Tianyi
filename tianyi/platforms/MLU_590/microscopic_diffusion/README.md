# Microscopic Diffusion on MLU590

[Fictiverse’s Microscopic Diffusion](https://huggingface.co/Fictiverse/Stable_Diffusion_Microscopic_model) is a Stable Diffusion model for generating microscope-style images. The first run downloads the checkpoint from Hugging Face and uses the [same sampling settings](../../../models/microscopic_diffusion/config.json) used on A100.

## Setup

The MLU590 image uses shared math tables for CLIP and the timestep embeddings. If the tables are missing, build them once on an A100 with PyTorch 2.6.0 and CUDA 12.4. Share the resulting `$HF_HOME/tianyi` directory with the MLU host.

```bash
python3 -m scripts.build_mlu590_sincos
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
python3 -m tianyi.platforms.MLU_590.text2video_zero_anime.tables
```

## Inference

Run from the repository root. The U-Net and VAE run on one MLU590. The CPU computes the initial noise and reproduces the rounding order of the text and time projections. Both platforms use PNDM with 50 steps, guidance 7.5 and a 512 × 512 output.

```bash
bash tianyi/platforms/MLU_590/microscopic_diffusion/run.sh \
    --prompt 'a microscopic photo of a grain of pollen' --seed 42 --output /outputs/microscopic_diffusion/pollen.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141 and scores them on CPU in the same Docker image. The archived scores were **0.48750** on MLU590 and **0.49375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model microscopic_diffusion
```
