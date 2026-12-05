# Wan2.1 LightX2V 720p Step and CFG Distillation (M001132)

The Q3_K_S model generates nine 400 × 400 frames at 8 fps with a rank-64 LoRA. The scoring video preserves the decoded WebP pixels in FFV1.

```bash
bash tianyi/platforms/MLU_590/wan21_lightx2v_720p_step_cfg_distill/run.sh --image /outputs/input.jpg --prompt 'A bear in the water' --output /outputs/bear.mkv
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_lightx2v_720p_step_cfg_distill
```

The archived outputs averaged **0.7173404322337231** across ten VBench I2V dimensions with CPU scoring.
