# Remade Jungle on MLU590

Jungle is a Wan2.1 I2V 14B LoRA for animating vegetation around a subject. The shared MLU590 image downloads the scaled FP8 base and adapter from Hugging Face, expands the base weights to FP16 and applies the adapter at strength 1. The workflow renders 17 frames at 512 × 512 and 8 fps using 30 Euler steps and CFG 6. [Adapter](https://huggingface.co/Remade-AI/Jungle/tree/2f46f5e10ae0a944dd866dcf3d691c937ae27bfb) · [Workflow](../../../models/remade_jungle/workflow.json)

## Inference

From the repository root, put a reference image at `outputs/remade_jungle/reference.jpg`. Use the trigger phrase in the example when prompting for the jungle transformation.

```sh
bash tianyi/platforms/MLU_590/remade_jungle/run.sh \
  --image /outputs/remade_jungle/reference.jpg \
  --prompt '1ung13 jungle transformation, vines grow across a stone arch' \
  --seed 42 --output /outputs/remade_jungle/sample.mp4
```

## Evaluation

The evaluator downloads 15 VBench I2V condition images and uses their original prompts, which omit the trigger phrase. The archived MLU590 score was **0.779226** across ten dimensions on this untriggered subset. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_jungle
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_jungle/vbench-i2v15-mlu590/`.
