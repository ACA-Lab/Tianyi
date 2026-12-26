# Yume-I2V-540P on MLU590

[Yume-I2V](https://github.com/stdstu12/YUME/tree/111c3fab7fb020d1e261a68be6ec78a3fecc8d5b) animates a still image from a text prompt. The [A100 sampler](../../../models/yume_i2v_540p/config.json) uses 50 Euler steps, guidance 5 and a schedule shift of 3. Each clip has 32 frames at 960 × 544 and 16 fps.

## Inference

The first run downloads the [checkpoint](https://huggingface.co/stdstu123/Yume-I2V-540P/tree/4eb626b3f5c92e65f8b173c571b760a9ca7b1020) and writes `outputs/yume-i2v-540p.mp4`. The BF16 transformer fits on one MLU590, so FSDP runs without sharding. The A100 run used six cards. Both runs encode text with T5 on the CPU.

Example input · [input.jpg](../../../models/yume_i2v_540p/input.jpg)

```bash
bash tianyi/platforms/MLU_590/yume_i2v_540p/run.sh \
  --image /workspace/tianyi/models/yume_i2v_540p/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 clips from fixed images and prompts with seeds 42–56. The mean over ten dimensions was **0.830821** on MLU590 and **0.806982** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model yume_i2v_540p
```
