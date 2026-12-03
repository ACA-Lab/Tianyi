# Min Illust Background Diffusion

The A100 run used `sjh_style_v1_iter2250.safetensors` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net ran in FP16 and the bundled VAE decoded in FP32. [Checkpoint](https://huggingface.co/ProGamerGov/Min-Illust-Background-Diffusion/tree/b7cb02a707efcbe2a6d95c590fa484c900661ecd)

```bash
bash tianyi/models/min_illust_background_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model min_illust_background_diffusion
```

The archived 100-prompt evaluation passed 76/80 single-object and 5/20 two-object prompts. Mean category accuracy was **0.6**. [GenEval protocol](../../../evaluation/geneval/README.md)
