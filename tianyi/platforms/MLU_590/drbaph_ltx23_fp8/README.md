# Drbaph LTX-2.3 FP8

[Drbaph's FP8 checkpoint](https://huggingface.co/drbaph/LTX-2.3-FP8) generates video and audio from a reference image and a prompt. The two Euler stages share the reference image and a distilled LoRA at strength 0.5. The first stage uses the requested seed for eight steps. After spatial upscaling, the second stage runs three steps with seed 42.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590).

Example input · [bear.jpg](../../../models/drbaph_ltx23_fp8/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/drbaph_ltx23_fp8/run.sh \
  --image /workspace/tianyi/models/drbaph_ltx23_fp8/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

The launcher downloads the [checkpoint, Gemma encoder, LoRA and upscaler](../../../models/drbaph_ltx23_fp8/config.json) from Hugging Face. It runs the [A100 workflow](../../../models/drbaph_ltx23_fp8/workflow.json) with BF16 denoising on MLU590.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model drbaph_ltx23_fp8
```

[Evaluation](../../../../evaluation/vbench_i2v/README.md) uses the 15 reference images and prompts with first-stage seeds 42 through 56. Each clip has 121 frames at 1280 × 704 and 25 fps. The final score averages ten VBench dimensions.
