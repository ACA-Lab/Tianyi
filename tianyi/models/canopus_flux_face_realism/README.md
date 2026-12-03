# Canopus FLUX FaceRealism

Apply the Canopus LoRA to FLUX.1-dev in BF16 with model CPU offload on one A100. The archived run used 1024 × 1024 pixels, 50 steps, guidance 3.5 and a 512-token T5 limit. The model receives `Realism, ` followed by the submitted prompt. GenEval scores the original prompt. [Adapter](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-FaceRealism/tree/4eda8ba56ceaac22dee09ceb07aa5cb224d0f379) · [Sampling settings](config.json)

```sh
bash tianyi/models/canopus_flux_face_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/canopus_flux_face_realism/bench.png
```

The official detector marked 78/80 single-object and 17/20 two-object images correct. The mean category accuracy for the archived 100 prompts was **0.9125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model canopus_flux_face_realism
```
