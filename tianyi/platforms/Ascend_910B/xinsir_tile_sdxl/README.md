# Xinsir Tile ControlNet SDXL on Ascend 910B

The script reduces the input photo to 256 × 256 and upsamples it to 512 × 512. Xinsir [Tile ControlNet](https://huggingface.co/xinsir/controlnet-tile-sdxl-1.0) guides [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/xinsir_tile_sdxl/run.sh \
    --image /workspace/tianyi/models/xinsir_tile_sdxl/bench.jpg \
    --prompt "A wooden bench in a park" --seed 42 --output /outputs/xinsir.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) use [COCO reference photos](../../../../evaluation/geneval/coco_val2014.jsonl). The overall score was 0.5125.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model xinsir_tile_sdxl
```
