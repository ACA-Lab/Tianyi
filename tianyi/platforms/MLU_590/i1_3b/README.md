# i1-3B on MLU590

[Princeton's i1-3B](https://huggingface.co/zlab-princeton/i1-3B) generates 1024 × 1024 images with a T5Gemma text encoder and a FLUX.2 VAE. The [A100 sampler settings](../../../models/i1_3b/config.json) use BF16, 250 steps, guidance 12, CFG rescale 1 and a timestep shift of 0.3. The prompt goes directly to the encoder.

## Inference

Accept the access terms for [T5Gemma](https://huggingface.co/google/t5gemma-2b-2b-ul2-it) and [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev). Set `HF_TOKEN` for the first download. The sampler reads the shared A100 sine and cosine tables from `$HF_HOME/tianyi/a100-sincos`. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with PyTorch 2.6.0+cu124 and share that directory with the MLU host.

```sh
bash tianyi/platforms/MLU_590/i1_3b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model i1_3b
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141, one per prompt. The CPU scorer averages the single-object and two-object accuracies. The MLU590 run passed 25 of 80 single-object prompts and 0 of 20 two-object prompts for a score of 0.15625.
