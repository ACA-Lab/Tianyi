# VDO Hotshot-XL

Generate eight frames at 672 × 384 and 8 FPS with the original temporal UNet on one A100. The FP16 pipeline used Euler Ancestral sampling, 30 steps, guidance 5 and the negative prompt `blurry`. [Model weights](https://huggingface.co/vdo/Hotshot-XL/tree/79b5690316eaa36752fe3f500f0e8941d5a401dc) · [Author pipeline](https://github.com/hotshotco/Hotshot-XL/tree/cc01f7f82acff985a45f6214152c4a0ba033759f)

```bash
bash tianyi/models/vdo_hotshot_xl/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vdo_hotshot_xl/swimmer.mp4
```

All 15 archived clips decoded. The mean across 16 VBench dimensions was **0.546161**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model vdo_hotshot_xl
```
