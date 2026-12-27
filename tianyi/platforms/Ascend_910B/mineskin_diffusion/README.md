# Mineskin Diffusion on Ascend 910B

Generate a 64 × 64 RGBA skin with the [Mineskin checkpoint](https://huggingface.co/WiNE-iNEFF/Mineskin-Diffusion-v1.0) and 30 DDIM steps.

```bash
bash tianyi/platforms/Ascend_910B/mineskin_diffusion/run.sh --seed 42 --output-dir /outputs/skins
```

Compare seeds 42–141 with the first 100 [Minecraft skins](https://huggingface.co/datasets/honvert/minecraft-skins). The evaluator downloads the references and computes FID and KID on CPU.

```bash
python3 -m evaluation.minecraft_skins.evaluate_ascend910b --model mineskin_diffusion
```
