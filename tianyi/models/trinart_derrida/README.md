# TrinArt Derrida Characters v2

The A100 run used `derrida_final.ckpt` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder, U-Net and bundled VAE ran in FP16. [Checkpoint](https://huggingface.co/naclbit/trinart_derrida_characters_v2_stable_diffusion/tree/8be0b8a638c17ed3820e5026928c26fa0d75f85e)

```bash
bash tianyi/models/trinart_derrida/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model trinart_derrida
```

The archived 100-prompt evaluation passed 69/80 single-object and 7/20 two-object prompts. Mean category accuracy was **0.60625**. [GenEval protocol](../../../evaluation/geneval/README.md)
