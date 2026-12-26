# Stable Diffusion Naruto on Ascend 910B

[SD Naruto](https://huggingface.co/lambda/sd-naruto-diffusers) generates 512 × 512 images in 50 PNDM steps.

```bash
bash tianyi/platforms/Ascend_910B/sd_naruto/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_naruto/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sd_naruto
```
