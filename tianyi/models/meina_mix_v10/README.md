# MeinaMix V10

Generate an image with the archived FP16 Stable Diffusion pipeline.

```bash
bash tianyi/models/meina_mix_v10/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/meina_mix_v10/bench.png
```

The A100 run used `Meina V10 - baked VAE.safetensors`, 20 steps of `KDPM2AncestralDiscreteScheduler`, guidance scale 7.5 and a CUDA random generator. Karras sigma spacing was disabled in the scored run. [Checkpoint](https://huggingface.co/Meina/MeinaMix/tree/ff1db1369784ead73c86d91c7d2b2d66fc5e7361) · [Generation settings](config.json)

Run the complete 100-prompt evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model meina_mix_v10
```

The archived evaluation passed 75/80 single-object prompts and 8/20 two-object prompts. The mean category accuracy was **0.66875**. [GenEval protocol](../../../evaluation/geneval/README.md)
