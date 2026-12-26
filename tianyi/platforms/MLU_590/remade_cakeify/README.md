# Remade Cakeify on MLU590

[Cakeify](https://huggingface.co/Remade-AI/Cakeify) is a Wan2.1 image-to-video LoRA for turning a subject into a decorated cake. The launcher downloads the [pinned weights](../../../models/remade_cakeify/config.json) from Hugging Face. WanVideoWrapper applies the checkpoint’s FP32 scales before loading the transformer in BF16.

## Inference

The [workflow](../../../models/remade_cakeify/workflow.json) uses 30 DPM++ steps, CFG 6 and shift 5. It produces 33 frames at 480 × 480 and 16 fps.

Example input · [mug.png](../../../models/remade_cakeify/mug.png)

```bash
bash tianyi/platforms/MLU_590/remade_cakeify/run.sh \
  --image /workspace/tianyi/models/remade_cakeify/mug.png \
  --prompt 'Make the object look like a decorated cake.' \
  --seed 42 --output /outputs/cakeify.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_cakeify
```

The [VBench I2V subset](../../../../evaluation/vbench_i2v/README.md) uses the 15 original prompts without adding a Cakeify trigger. Generation runs on MLU590 with seeds 42–56. The CPU scorer uses mixed-precision CLIP. The ten-dimension mean was **0.777935** on MLU590 and **0.778624** on A100.
