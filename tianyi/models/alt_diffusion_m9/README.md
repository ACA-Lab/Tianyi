# AltDiffusion-m9 on A100

[AltDiffusion-m9](https://huggingface.co/BAAI/AltDiffusion-m9/tree/a5ea9e304bcf00e9d6ca28fbf81032ac31ebf624) generates images from multilingual text prompts. The launcher downloads the model from Hugging Face and loads the multilingual RoBERTa encoder and the bundled safety checker.

## Inference

The model runs in FP16 on one A100. It uses DPM-Solver++ for 25 steps at 512 × 512 with guidance 7.5. A seeded CPU generator supplies the initial noise.

```sh
bash tianyi/models/alt_diffusion_m9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## GenEval

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model alt_diffusion_m9
```
