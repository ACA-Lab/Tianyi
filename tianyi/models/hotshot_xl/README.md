# Hotshot-XL

Generate eight frames at 672 × 384 and 8 FPS with the original temporal UNet on one A100. The FP16 pipeline used Euler Ancestral sampling, 30 steps, guidance 7.5 and the negative prompt `blurry`. [Model weights](https://huggingface.co/hotshotco/Hotshot-XL/tree/300d6a691ab6d62e74348f2e0d430e6d82ee2864) · [Author pipeline](https://github.com/hotshotco/Hotshot-XL/tree/cc01f7f82acff985a45f6214152c4a0ba033759f)

```bash
bash tianyi/models/hotshot_xl/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hotshot_xl/swimmer.mp4
```

All 15 archived clips decoded. The mean across 16 VBench dimensions was **0.61578**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model hotshot_xl
```
