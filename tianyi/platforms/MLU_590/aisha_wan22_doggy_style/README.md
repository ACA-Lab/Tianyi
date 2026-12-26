# Aisha Wan 2.2 Doggy Style on MLU590

This Wan 2.2 I2V adapter runs on the high-noise expert. The low-noise expert uses the shared DR34ML4Y weights. Both strengths are 1.0. The launcher downloads the [pinned adapters](../../../models/aisha_wan22_doggy_style/config.json) and [base model](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) from Hugging Face.

## Inference

Example input · [bear.jpg](../../../models/aisha_wan22_doggy_style/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/aisha_wan22_doggy_style/run.sh \
  --image /workspace/tianyi/models/aisha_wan22_doggy_style/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan.mp4
```

The MLU runs both denoisers with 20 UniPC steps, flow shift 4 and guidance 5. The CPU solves the small UniPC coefficient system. Output is 17 frames at 288 × 448 and 8 fps.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model aisha_wan22_doggy_style
```

VBench I2V uses 15 image and prompt pairs with seeds 42–56. The mean over ten dimensions was 0.827178 on MLU590 and 0.827031 on A100.
