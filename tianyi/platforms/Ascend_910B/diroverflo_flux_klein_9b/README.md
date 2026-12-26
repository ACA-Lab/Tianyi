# Diroverflo FLUX.2 Klein 9B LoRA on Ascend 910B

Accept the [Klein Base 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and sign in to Hugging Face. The [Diroverflo LoRA](https://huggingface.co/diroverflo/FLux_Klein_9B_NSFW) runs at 512 × 512 with 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/diroverflo_flux_klein_9b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/diroverflo_flux_klein_9b/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model diroverflo_flux_klein_9b
```
