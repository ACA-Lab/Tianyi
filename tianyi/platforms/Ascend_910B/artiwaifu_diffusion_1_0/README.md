# ArtiWaifu Diffusion 1.0 on Ascend 910B

Use the [checkpoint](https://huggingface.co/Eugeoter/artiwaifu-diffusion-1.0) with the [A100 settings](../../../models/artiwaifu_diffusion_1_0/config.json).

```bash
bash tianyi/platforms/Ascend_910B/artiwaifu_diffusion_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/artiwaifu_diffusion_1_0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model artiwaifu_diffusion_1_0
```
