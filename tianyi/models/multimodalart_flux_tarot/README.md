# FLUX Tarot v1 LoRA

Apply the Tarot v1 LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 768 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/multimodalart/flux-tarot-v1/tree/d2700dd8c2956338a384c367ef2809b826cc81da) · [Sampling settings](config.json)

```sh
bash tianyi/models/multimodalart_flux_tarot/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/multimodalart_flux_tarot/bench.png
```

GenEval accepted 79/80 single-object images and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.96875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model multimodalart_flux_tarot
```
