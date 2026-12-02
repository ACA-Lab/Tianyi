# Vintedois Diffusion v0.1

Vintedois is a text-to-image model trained for short prompts. This evaluation uses the original GenEval prompts, a 512 × 512 output, a guidance scale of 7.5 and the checkpoint's PNDM scheduler. The A100 run used float16, 50 denoising steps and a CPU random generator. [Model card](https://huggingface.co/22h/vintedois-diffusion-v0-1/tree/69a0886380052da9cbae1573c864d91752725dc9) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/vintedois_diffusion_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/vintedois_diffusion_v0_1/bench.png
```

Run the complete 100-image GenEval evaluation from the same directory.

```bash
python3 evaluation/geneval/evaluate.py --model vintedois_diffusion_v0_1
```

The archived run scored **0.65**. The detector accepted 80 of 80 single-object prompts and 6 of 20 two-object prompts. GenEval averages the two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)
