# FALAI FLUX.2-dev Turbo Q8_0

Generate 768 × 768 images on one A100 with the merged Q8_0 FLUX.2-dev transformer, scaled FP8 Mistral encoder and FLUX.2 VAE. The archived workflow used eight Euler steps and embedded guidance 4. [Checkpoint](https://huggingface.co/alb3530/Flux.2-dev-FALAI-Turbo-Merged-GGUF/tree/0db590119204d054fbc76e768e0f2d5f3729b731) · [Workflow](workflow.json)

```sh
bash tianyi/models/falai_flux2_dev_turbo_q8_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/falai_flux2_dev_turbo_q8_0/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model falai_flux2_dev_turbo_q8_0
```
