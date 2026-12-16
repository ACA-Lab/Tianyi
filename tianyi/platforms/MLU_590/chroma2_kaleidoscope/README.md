# Chroma2 Kaleidoscope on MLU590

[Chroma2 Kaleidoscope](https://huggingface.co/lodestones/Chroma2-Kaleidoscope/tree/7b2212134813e2a63dc8ccde06065992c9d706de) generates images from text with a Qwen3 4B encoder and a FLUX.2 VAE. The [A100 workflow](../../../models/chroma2_kaleidoscope/workflow.json) uses Euler sampling with Flux2Scheduler, 20 steps and guidance 3.5 at 768 × 768.

## Inference

The first run downloads the checkpoint, text encoder and VAE from the [pinned Hugging Face revisions](../../../models/chroma2_kaleidoscope/config.json). On MLU590, the attention layers round normalized queries and keys to BF16 before applying the learned scale.

```sh
bash tianyi/platforms/MLU_590/chroma2_kaleidoscope/run.sh \
    --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images on the MLU and scores them on the CPU. The mean of the single-object and two-object accuracies was **0.625** on both platforms.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model chroma2_kaleidoscope
```
