# Pony Diffusion V6 XL on Ascend 910B

Generate a 512 × 512 image with [Pony Diffusion V6 XL](https://huggingface.co/stablediffusionapi/Pony-Diffusion-V6-XL).

```bash
bash tianyi/platforms/Ascend_910B/pony_diffusion_v6_xl/run.sh --prompt 'A pegasus flying over a forest at dawn' --seed 42 --output /outputs/pony_diffusion_v6_xl.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pony_diffusion_v6_xl
```
