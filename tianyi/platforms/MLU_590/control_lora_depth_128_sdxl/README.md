# SDXL Depth Control-LoRA Rank 128 on MLU590

[Control-LoRA](https://huggingface.co/stabilityai/control-lora/tree/75590eb0e7868d3d0f1581b5126d487b33c7fdb4) uses a depth map to preserve the spatial layout of a reference photo. The [SDXL workflow](../../../models/control_lora_depth_128_sdxl/workflow.json) applies the rank-128 weights at strength 1 throughout 30 Euler ancestral steps. It uses CFG 8, the normal scheduler and the negative prompt `black and white`.

## Inference

The launcher downloads SDXL, Control-LoRA and [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) from Hugging Face. ComfyUI writes a 1024 × 1024 image.

Example input · [bench.jpg](../../../models/control_lora_depth_128_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/control_lora_depth_128_sdxl/run.sh \
  --image /workspace/tianyi/models/control_lora_depth_128_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval uses [100 COCO references](../../../../evaluation/geneval/coco_val2014_553.jsonl) with seeds 42–141.
On A100, use the `MLU_590` branch to generate the depth maps once. Share `$HF_HOME/tianyi/midas-dpt` with the MLU host.

```bash
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas --model control_lora_depth_128_sdxl
```

Run on MLU590 with the same cache.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model control_lora_depth_128_sdxl
```

Add `--full` to both commands to evaluate all 553 prompts.
