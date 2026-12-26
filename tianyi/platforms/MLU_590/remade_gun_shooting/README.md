# Remade Gun-Shooting on MLU590

Remade Gun-Shooting is a Wan2.1 I2V LoRA. The shared MLU590 image downloads the scaled FP8 base and the [published adapter](https://huggingface.co/Remade-AI/Gun-Shooting/tree/f550e62c10ad9a25dbab34df34094ccc60b98de3). The MLU loader expands the scaled weights to FP16. Both platforms use the [same workflow](../../../models/remade_wan_i2v.json) with LoRA strength 1, shift 5, 30 Euler steps and guidance 6. It renders 33 frames at 480 × 320 and encodes them as H.264 at 8 fps.

Put a reference image at `outputs/remade_gun_shooting/reference.jpg` and run from the repository root.

```bash
bash tianyi/platforms/MLU_590/remade_gun_shooting/run.sh \
  --image /outputs/remade_gun_shooting/reference.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade_gun_shooting/sample.mp4
```

Run the same 15 VBench I2V image and prompt pairs used on A100. The evaluator downloads the public inputs and reports the mean of ten dimension scores.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_gun_shooting
```
