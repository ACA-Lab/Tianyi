# Vintedois Diffusion v0.2

Vintedois is a text-to-image model trained for short prompts. This evaluation uses the original GenEval prompts, a 512 × 512 output, a guidance scale of 7.5 and the checkpoint's PNDM scheduler. The A100 run used float16, 25 denoising steps and a CUDA random generator. [Model card](https://huggingface.co/22h/vintedois-diffusion-v0-2/tree/20ca5b0d821f190652e41865fa4a2a5584e2ef33) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/vintedois_diffusion_v0_2/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/vintedois_diffusion_v0_2/bench.png
```

Run the complete 100-image GenEval evaluation from the same directory.

```bash
python3 evaluation/geneval/evaluate.py --model vintedois_diffusion_v0_2
```

The archived run scored **0.5375**. The detector accepted 74 of 80 single-object prompts and 3 of 20 two-object prompts. GenEval averages the two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)
