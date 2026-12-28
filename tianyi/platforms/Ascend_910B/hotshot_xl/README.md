# Hotshot-XL on Ascend 910B

The runner downloads [Hotshot-XL](https://huggingface.co/hotshotco/Hotshot-XL) and generates eight 672 × 384 frames at 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/hotshot_xl/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

Score all 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model hotshot_xl
```
