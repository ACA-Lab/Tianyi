# VDO Hotshot-XL on MLU590

Hotshot-XL generates one-second clips from text using SDXL and a temporal UNet. The shared MLU590 image runs the original FP16 pipeline with Euler Ancestral sampling at 672 × 384, 30 steps and guidance 5. The runner downloads the pinned checkpoint from Hugging Face and writes eight frames at 8 FPS. [Checkpoint](https://huggingface.co/vdo/Hotshot-XL/tree/79b5690316eaa36752fe3f500f0e8941d5a401dc)

```bash
bash tianyi/platforms/MLU_590/vdo_hotshot_xl/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vdo_hotshot_xl/swimmer.mp4
```

The 15-prompt VBench T2V run scored **0.541713** on MLU590, compared with **0.546146** in the matched A100 baseline. The score is the mean over all 16 dimensions. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model vdo_hotshot_xl
```
