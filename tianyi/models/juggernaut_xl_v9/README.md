# Juggernaut XL v9

Generate an image on one A100.

```sh
bash tianyi/models/juggernaut_xl_v9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xl_v9/bench.png
```

The archived GenEval run used the FP16 component files, including the position IDs published with both text encoders. It promoted the VAE to FP32 for decoding and used a DDPM scheduler with trailing timestep spacing, 50 steps, guidance 7.5 and a CPU generator at 512 × 512. [Published checkpoint](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/tree/cf419233522daa0b9ea36c3aff98fa2cab1fb0fb) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model juggernaut_xl_v9
```

The archived detector marked 80/80 single-object and 14/20 two-object images correct. The mean category accuracy is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
