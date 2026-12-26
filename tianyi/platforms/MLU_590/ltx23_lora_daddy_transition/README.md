# Lora-Daddy LTX-2.3 Transition on MLU590

This image-to-video LoRA guides the transition from a still image to a short
clip. The workflow applies the adapter at strength 1.0 and generates 33 frames
at 576 × 320 and 24 fps. It uses 30 Euler ancestral CFG++ steps with CFG 4.
The MLU runs the BF16 denoiser. Gemma and the video VAE run on CPU.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the [pinned weights](config.json) from Hugging Face.
For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100
and copy `tianyi/a100-sincos` into the MLU host's `HF_HOME`.

Example input · [bear.jpg](../../../models/ltx23_lora_daddy_transition/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx23_lora_daddy_transition/run.sh \
  --image /workspace/tianyi/models/ltx23_lora_daddy_transition/bear.jpg \
  --prompt 'A bear turns its head toward the river bank.' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_lora_daddy_transition
```

The evaluator downloads the VBench I2V inputs and generates one clip per
image and prompt pair with seeds 42–56. The mean across ten dimensions
was 0.736712 on MLU590 and 0.734983 on A100.
