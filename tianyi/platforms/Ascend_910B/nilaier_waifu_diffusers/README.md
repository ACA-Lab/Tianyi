# Nilaier Waifu Diffusers on Ascend 910B

Generate a 512 × 512 image with [Waifu Diffusers](https://huggingface.co/Nilaier/Waifu-Diffusers) and 50 PNDM steps.

```bash
bash tianyi/platforms/Ascend_910B/nilaier_waifu_diffusers/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nilaier_waifu_diffusers/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nilaier_waifu_diffusers
```
