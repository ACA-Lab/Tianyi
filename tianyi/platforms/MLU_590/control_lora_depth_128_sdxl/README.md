# SDXL Depth Control-LoRA Rank 128 on MLU590

[Control-LoRA](https://huggingface.co/stabilityai/control-lora/tree/75590eb0e7868d3d0f1581b5126d487b33c7fdb4) uses a depth map to preserve the spatial layout of a reference photo. The [SDXL workflow](../../../models/control_lora_depth_128_sdxl/workflow.json) applies the rank-128 weights at strength 1 throughout 30 Euler ancestral steps. It uses CFG 8, the normal scheduler and the negative prompt `black and white`.

## Inference

Place a photo in `outputs/reference.jpg`. The launcher downloads SDXL, Control-LoRA and [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) from Hugging Face. ComfyUI writes a 1024 × 1024 image.

```sh
bash tianyi/platforms/MLU_590/control_lora_depth_128_sdxl/run.sh --image /outputs/reference.jpg \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval uses the same 100 COCO depth maps as the [MiDaS adapter](../t2i_adapter_midas_sdxl/README.md). If the cache is empty, build it once on A100 and share `$HF_HOME/tianyi/midas-dpt` with the MLU host.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas
```

MLU590 generates the images with seeds 42–141. The CPU evaluator measured a mean category accuracy of 0.6000 on MLU590 and 0.5875 on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model control_lora_depth_128_sdxl
```
