# Xinsir Scribble ControlNet SDXL on Ascend 910B

The script extracts black strokes on a white background from the input photo. Xinsir [Scribble ControlNet](https://huggingface.co/xinsir/controlnet-scribble-sdxl-1.0) guides [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/xinsir_scribble_sdxl/run.sh \
    --image /workspace/tianyi/models/xinsir_scribble_sdxl/bench.jpg \
    --prompt "A wooden bench in a park" --seed 42 --output /outputs/xinsir.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) use [COCO reference photos](../../../../evaluation/geneval/coco_val2014.jsonl). The overall score was 0.4500.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model xinsir_scribble_sdxl
```
