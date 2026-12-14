# FLUX.1-dev SRPO on MLU590

[FLUX.1-dev SRPO](https://huggingface.co/rockerBOO/flux.1-dev-SRPO/tree/7adc0b0d6cc5e11df02f18cb9f64e6fdd07e3bd8) replaces the FLUX.1-dev transformer with a version trained using Semantic Relative Preference Optimization. The [BF16 preset](../../../models/rockerboo_flux_srpo_bf16/config.json) uses the author's guidance 3.5 and 1024 × 1024 resolution. Both platforms keep the 28 steps used in the A100 evaluation.

## Inference

Run from the repository root. The first run downloads the SRPO transformer from Hugging Face and the other FLUX.1-dev components from ModelScope. A CPU generator supplies the initial noise. Both text encoders, the transformer and the VAE run on one MLU590.

```sh
bash tianyi/platforms/MLU_590/rockerboo_flux_srpo_bf16/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rockerboo_flux_srpo_bf16/bench.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rockerboo_flux_srpo_bf16
```

The [GenEval subset](../../../../evaluation/geneval/README.md) pairs 100 prompts with seeds 42–141. The score averages the accuracies for 80 single-object prompts and 20 two-object prompts.
