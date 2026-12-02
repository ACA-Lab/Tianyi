# Shakker FLUX Text Poster

Generate an image with the Text Poster LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Text-Poster/tree/0be8bb508a393379cc3be31108b4767a925425d3) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_text_poster/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_text_poster/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 72/80 single-object and 16/20 two-object images, yielding mean category accuracy **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_text_poster
```
