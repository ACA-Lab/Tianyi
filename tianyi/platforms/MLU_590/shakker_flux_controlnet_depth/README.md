# Shakker FLUX.1-dev Depth ControlNet on MLU590

[Shakker Depth ControlNet](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth) uses a depth map from DPT Hybrid MiDaS to guide the layout of a new image. The [A100 settings](../../../models/shakker_flux_controlnet_depth/config.json) use 24 steps at 512 × 512, guidance 3.5 and control strength 0.5. The BF16 pipeline stays on one MLU590.

## Inference

Build the [noise tables](../chronoedit_14b/README.md#inference) once on A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```sh
python3 -m scripts.build_mlu590_sincos
```

The launcher downloads FLUX.1-dev from ModelScope and the ControlNet and MiDaS weights from Hugging Face.

Example input · [bench.jpg](../../../models/shakker_flux_controlnet_depth/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/shakker_flux_controlnet_depth/run.sh \
  --image /workspace/tianyi/models/shakker_flux_controlnet_depth/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/shakker_flux_controlnet_depth/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. Prepare the [COCO](../../../../evaluation/geneval/coco_val2014.jsonl) depth maps once on A100 and share `$HF_HOME/tianyi/midas-dpt` so both devices use the same pixels.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas --model shakker_flux_controlnet_depth
```

Run on MLU590. The CPU scorer averages accuracy on 80 single-object prompts and 20 two-object prompts.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_controlnet_depth
```
