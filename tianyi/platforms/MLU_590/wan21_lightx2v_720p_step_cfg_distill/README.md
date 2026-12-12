# Wan2.1 LightX2V 720p Step and CFG Distillation (M001132)

The Q3_K_S model generates nine frames at 8 fps with a rank-64 LoRA. The workflow scales the input to fit 163,840 pixels and rounds both dimensions down to multiples of 16. The 15 square VBench images produce 400 × 400 frames. The scoring video preserves the decoded WebP pixels in FFV1.

```bash
bash tianyi/platforms/MLU_590/wan21_lightx2v_720p_step_cfg_distill/run.sh --image /outputs/input.jpg --prompt 'A bear in the water' --seed 42 --output /outputs/bear.mkv
```

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_lightx2v_720p_step_cfg_distill
```

The archived outputs averaged **0.7173404322337231** across ten VBench I2V dimensions with CPU scoring.
