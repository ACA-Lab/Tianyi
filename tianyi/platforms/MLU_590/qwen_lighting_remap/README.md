# Qwen Edit 2511 Lighting Remap on MLU590

This adapter changes the lighting direction and color using a solid color block drawn on the source image. It runs the same ComfyUI graph as the A100 entry, with four Euler steps, CFG 1 and the adapter at strength 1. The launcher downloads the fixed checkpoints from Hugging Face. The diffusion weights are expanded to BF16 on the host. The text encoder keeps packed FP8 weights and expands each layer in FP32 on the CPU.

## Inference

Put a source image in `outputs/source.png`. Save this request as `outputs/relight.jsonl`, adjusting the color and inclusive rectangle coordinates to suit the image.

```json
{"image":"/outputs/source.png","prompt":"Add warm light from the upper left.","seed":42,"color":"#ffcc88","rectangle":[16,16,96,96],"output":"/outputs/relight.png"}
```

```sh
bash tianyi/platforms/MLU_590/qwen_lighting_remap/run.sh --requests /outputs/relight.jsonl
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_lighting_remap
```

The evaluator downloads 50 ImgEdit sources and uses the recorded color-block placements. The Judge sees the unpainted source and the generated image. The archived normalized score was 0.692 on MLU590 and 0.662 on A100. The evaluator writes `metrics.json` under `outputs/qwen_lighting_remap/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
