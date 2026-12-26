# TrinArt Characters 19.2M on MLU590

[TrinArt Characters](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1/tree/8c75dc1b13814f23c5b42faee86dcd880767d26b) generates anime illustrations from text. The [A100 run](../../../models/trinart_cuda_successor) used this successor to TrinArt. The scores below cover this checkpoint only. The original epoch3 weights were never tested.

## Setup

The launcher downloads the checkpoint and bundled VAE from Hugging Face. Both platforms use [the same sampling settings](../../../models/trinart_cuda_successor/config.json). If the shared Hugging Face cache lacks the noise and CLIP tables, build them once on A100 with PyTorch 2.6.0+cu124. Share the resulting `$HF_HOME/tianyi` directory with the MLU host.

```sh
python3 -m scripts.build_mlu590_sincos
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
```

## Inference

The runner generates a 512 × 512 image in FP16 with 50 PNDM steps and guidance 7.5. The CPU reconstructs the initial noise from the seed and handles CLIP reductions, the first UNet convolution and its following GroupNorm. The remaining denoising layers and VAE run on MLU590.

```sh
bash tianyi/platforms/MLU_590/trinart_cuda_successor/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_cuda_successor/bench.png
```

## GenEval

The evaluation generates 100 images with seeds 42–141 and runs the detector on CPU. It averages the single-object and two-object success rates. MLU590 scored **0.41875** (59/80 and 2/20), compared with **0.4125** on A100 (58/80 and 2/20).

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model trinart_cuda_successor
```
