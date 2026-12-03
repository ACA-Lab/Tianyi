# FLUX Handwriting LoRA

Apply the Handwriting LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/fofr/flux-handwriting/tree/2a33e459921f01be1897ae3cdbb601cf1579bc29) · [Sampling settings](config.json)

```sh
bash tianyi/models/fofr_flux_handwriting/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fofr_flux_handwriting/bench.png
```

GenEval accepted 79/80 single-object images and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.96875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model fofr_flux_handwriting
```
