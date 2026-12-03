# Jovie MJ5 FLUX LoRA

Generate an image with Jovie's MJ5 adapter on FLUX.1-dev. The archived A100 run used FP16 with FP32 VAE decoding, 512 × 512 images, 50 FlowMatch Euler steps, guidance 7.5 and CPU-seeded noise. [Adapter](https://huggingface.co/Jovie/Midjourney/tree/f231dd808a1112434d465bf24c8d05d5523f89d4) · [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)

```bash
bash tianyi/models/jovie_flux_mj5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model jovie_flux_mj5
```

The archived evaluation used the original GenEval prompts and passed 79/80 single-object and 13/20 two-object prompts. Mean category accuracy was **0.81875**. [GenEval protocol](../../../evaluation/geneval/README.md)
