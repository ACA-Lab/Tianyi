# Aisha Wan 2.2 Nursing on MLU590

This Wan 2.2 image-to-video workflow pairs the Nursing high-noise LoRA with the DR34ML4Y low-noise LoRA. Both strengths are 1.0. The launcher downloads the [pinned adapters](../../../models/aisha_wan22_nursing/config.json) and [base model](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) from Hugging Face.

## Inference

Example input · [bear.jpg](../../../models/aisha_wan22_nursing/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/aisha_wan22_nursing/run.sh \
  --image /workspace/tianyi/models/aisha_wan22_nursing/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/nursing.mp4
```

The MLU runs both denoisers with 20 UniPC steps, flow shift 4 and guidance 5. The CPU solves the small UniPC coefficient system. Output is 17 frames at 288 × 448 and 8 fps.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model aisha_wan22_nursing
```

VBench I2V uses 15 image and prompt pairs with seeds 42–56. The mean over ten dimensions was 0.766043 on MLU590 and 0.784574 on A100.
