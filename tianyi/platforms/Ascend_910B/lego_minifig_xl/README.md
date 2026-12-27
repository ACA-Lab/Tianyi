# LEGO Minifig XL on Ascend 910B

The runner downloads [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and the [LoRA](https://huggingface.co/nerijs/lego-minifig-xl). It adds `lego minifig of` to the prompt and sets the LoRA scale to 0.8.

```bash
bash tianyi/platforms/Ascend_910B/lego_minifig_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lego_minifig_xl/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model lego_minifig_xl
```
