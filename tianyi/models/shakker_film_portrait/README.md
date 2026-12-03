# FLUX Film Portrait LoRA

Apply the Film Portrait LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 768 × 1024 pixels, 24 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/Shakker-Labs/FilmPortrait/tree/74f498f944141287e7a8e62c85c66ac85e7df34f) · [Sampling settings](config.json)

```sh
bash tianyi/models/shakker_film_portrait/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_film_portrait/bench.png
```

GenEval accepted 80/80 single-object images and 11/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.775**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_film_portrait
```
