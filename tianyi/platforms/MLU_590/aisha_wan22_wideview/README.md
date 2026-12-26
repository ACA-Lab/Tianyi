# Aisha Wan 2.2 Wideview on MLU590

Wideview animates a still image with Wan 2.2 I2V. The high-noise expert uses the Wideview LoRA and the low-noise expert uses DR34ML4Y. Both strengths are 1.0. The launcher downloads the [pinned adapters](../../../models/aisha_wan22_wideview/config.json) and [base model](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) from Hugging Face.

## Inference

Example input · [bear.jpg](../../../models/aisha_wan22_wideview/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/aisha_wan22_wideview/run.sh \
  --image /workspace/tianyi/models/aisha_wan22_wideview/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wideview.mp4
```

The MLU runs both denoisers with 20 UniPC steps, flow shift 4 and guidance 5. The CPU solves the small UniPC coefficient system. Output is 17 frames at 288 × 448 and 8 fps.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model aisha_wan22_wideview
```

VBench I2V uses 15 image and prompt pairs with seeds 42–56. The mean over ten dimensions was 0.788741 on MLU590 and 0.788349 on A100.
