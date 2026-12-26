# SDXL Depth Control-LoRA Rank 128 on A100

[Control-LoRA](https://huggingface.co/stabilityai/control-lora/tree/75590eb0e7868d3d0f1581b5126d487b33c7fdb4) uses a depth map to preserve the spatial layout of a reference photo. The [SDXL workflow](workflow.json) applies the rank-128 weights at strength 1 throughout 30 Euler ancestral steps. It uses CFG 8, the normal scheduler and the negative prompt `black and white`.

## Inference

The launcher downloads SDXL, Control-LoRA and [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) from Hugging Face. ComfyUI writes a 1024 × 1024 image.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/control_lora_depth_128_sdxl/run.sh --image /workspace/tianyi/models/control_lora_depth_128_sdxl/bench.jpg \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval uses [100 COCO references](../../../evaluation/geneval/coco_val2014_553.jsonl) with seeds 42–141.

```bash
python3 evaluation/geneval/evaluate.py --model control_lora_depth_128_sdxl
```

Add `--full` to evaluate all 553 prompts.
