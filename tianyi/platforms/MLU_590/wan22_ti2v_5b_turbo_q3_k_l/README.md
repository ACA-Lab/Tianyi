# Wan2.2 TI2V 5B Turbo Q3_K_L on MLU590

This workflow animates a reference image with the Q3_K_L Turbo transformer, scaled FP8 UMT5-XXL and the Wan2.2 VAE from Hugging Face. The shared A100 graph uses four Euler steps, the simple schedule, CFG 1 and shift 5. It generates 121 frames at 1280 × 704 and 16 fps. The MLU590 run used one 80 GiB card. [Checkpoint](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/tree/9873ba175b4b204a81f4a43c9644e6c385ee4459)

Example input · [bear.jpg](../../../models/wan22_ti2v_5b_turbo_q3_k_l/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan22_ti2v_5b_turbo_q3_k_l/run.sh \
  --image /workspace/tianyi/models/wan22_ti2v_5b_turbo_q3_k_l/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/wan22_ti2v_turbo/bear.mp4
```

The 15-video VBench I2V mean was **0.734358** on MLU590 and **0.734567** on A100. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_ti2v_5b_turbo_q3_k_l
```
