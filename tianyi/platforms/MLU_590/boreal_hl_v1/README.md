# Boreal-HL v1 on MLU590

Boreal-HL applies a rank-32 LoRA to 200 HunyuanVideo double-block layers at strength 0.6. The shared image downloads the base model, text encoders and adapter from Hugging Face. It generates 17 frames at 512 × 512 and 24 fps with 36 reverse Euler steps, flow shift 7 and embedded guidance 6. [Adapter](https://huggingface.co/kudzueye/boreal-hl-v1/tree/e4e1f396fb85804adbb9dc5396ceffe1e1a9b6d4) · [Sampling settings](../../../models/boreal_hl_v1/config.json)

## Inference

The sampler uses native packed PyTorch attention on MLU. The DiT runs in BF16 with an FP32 output projection. Sequential CPU offload keeps weights on the host until the MLU needs them.

```sh
bash tianyi/platforms/MLU_590/boreal_hl_v1/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/boreal_hl_v1/sample.mp4
```

## Evaluation

The evaluator checks that each of the 15 fixed prompts produces a 17-frame clip. Three VBench CLIP dimensions run on MLU590 and the other 13 run on CPU. The archived mean was **0.677962**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model boreal_hl_v1
```
