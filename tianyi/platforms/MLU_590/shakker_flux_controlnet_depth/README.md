# Shakker Labs FLUX.1-dev Depth ControlNet on MLU590

[Depth ControlNet](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth) guides FLUX.1-dev with a depth map from an RGB photo. The [A100 settings](../../../models/shakker_flux_controlnet_depth/config.json) use 512 × 512 images, 20 steps, guidance 3.5 and control strength 0.5.

## Inference

For a new cache, run these commands once on A100 and share `$HF_HOME/tianyi` with the MLU host. The sampler uses the sine and cosine tables for its two noise draws. CLIP uses the reciprocal square root table for normalization.

```bash
python3 -m scripts.build_mlu590_sincos
python3 -m tianyi.platforms.MLU_590.kohaku_xl_epsilon.tables
```

The first run downloads FLUX.1-dev from ModelScope and ControlNet and MiDaS from Hugging Face. MLU590 runs the diffusion model. The CPU handles CLIP normalization and the first T5 attention projections.

```bash
bash tianyi/platforms/MLU_590/shakker_flux_controlnet_depth/run.sh \
    --image /outputs/reference.jpg --prompt 'a photo of a bench' \
    --seed 42 --output /outputs/shakker_flux_controlnet_depth/bench.png
```

## GenEval

The 100 COCO depth maps are shared with [MiDaS SDXL](../t2i_adapter_midas_sdxl/README.md). If the cache is empty, prepare them on A100 and share `$HF_HOME/tianyi/midas-dpt`.

```bash
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas
```

Run [GenEval](../../../../evaluation/geneval/README.md) on the MLU host. The CPU scorer averages the single-object and two-object accuracy rates.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_controlnet_depth
```
