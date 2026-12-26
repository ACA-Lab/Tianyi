# Remade Laughing on MLU590

[Laughing](https://huggingface.co/Remade-AI/Laughing) is a Wan2.1 LoRA that animates a person laughing from a single portrait. The launcher downloads the [pinned weights](../../../models/remade_laughing/config.json) from Hugging Face. WanVideoWrapper applies all 488 FP32 scale factors before loading the transformer in BF16.

## Inference

The [A100 workflow](../../../models/remade_laughing/workflow.json) and the MLU590 runner use 30 DPM++ steps, CFG 6 and shift 5. Both produce 33 frames at 480 × 480 and 16 fps. The author’s original graph uses 81 frames at 720 × 720.

Example input · [portrait.jpg](../../../models/remade_laughing/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/remade_laughing/run.sh \
  --image /workspace/tianyi/models/remade_laughing/portrait.jpg \
  --prompt 'A person smiles and starts laughing.' \
  --seed 42 --output /outputs/laughing.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_laughing
```

The [VBench I2V runner](../../../../evaluation/vbench_i2v/README.md) generates 15 videos on MLU590 with seeds 42–56. It keeps the original prompts and scores the videos on CPU with mixed-precision CLIP. The ten-dimension mean was **0.826759** on MLU590 and **0.827289** on A100.
