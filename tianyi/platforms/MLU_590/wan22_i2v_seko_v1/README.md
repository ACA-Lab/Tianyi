# Wan2.2 I2V Seko V1 (M001141)

The high- and low-noise experts each run two denoising steps. MLU uses real-valued RoPE and the BF16 fallback in LightX2V's SGL RMSNorm.

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_seko_v1/run.sh --image /outputs/input.jpg --prompt 'A bear in the water' --output /outputs/bear.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_seko_v1
```

The archived 81-frame VBench I2V run scored **0.774606608849684** across ten dimensions.
