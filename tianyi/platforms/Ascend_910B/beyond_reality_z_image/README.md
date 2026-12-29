# Beyond Reality Super Z-Image 3.0 BF16 on Ascend 910B

The first run downloads [Beyond Reality](https://huggingface.co/Nurburgring/BEYOND_REALITY_Z_IMAGE/tree/86c0558acf83072afa3183b10beecda083dece37), the [Qwen encoder](https://huggingface.co/Comfy-Org/Z-Image/tree/94d47a468ec820d29a5dc09d4642539d76d49542/split_files/text_encoders) and the [VAE](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6/vae).

```bash
bash tianyi/platforms/Ascend_910B/beyond_reality_z_image/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model beyond_reality_z_image
```

Both 910B and A100 scored **0.925** on the first 100 [GenEval prompts](../../../../evaluation/geneval/).
