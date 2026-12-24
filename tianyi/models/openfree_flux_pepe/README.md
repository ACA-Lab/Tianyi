# Pepe for FLUX

This LoRA adds the Pepe frog character to FLUX.1-dev. Describe the scene
and the launcher adds the trigger word `pepe`. The adapter strength is 1.0.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/openfree/pepe/tree/1fd59fefe05048d3ab24f18391683e27a0e53590)
from Hugging Face. It generates a 1024 × 1024 image in BF16 with 28 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/openfree_flux_pepe/run.sh \
    --prompt 'a frog holding a small umbrella in the rain' --seed 42 --output /outputs/openfree_flux_pepe.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141. The CPU generator supplies the initial noise for both platforms.

```bash
python3 evaluation/geneval/evaluate.py --model openfree_flux_pepe
```
