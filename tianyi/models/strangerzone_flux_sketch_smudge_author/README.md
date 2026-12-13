# FLUX Sketch Smudge LoRA on A100

[Sketch Smudge](https://huggingface.co/strangerzonehf/Flux-Sketch-Smudge-LoRA/tree/85e533b721630e176782e4f76c748ba2cea70d66)
draws pencil outlines and soft graphite shadows on paper. Start the prompt with
`Sketch Smudge` to use the style. The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

The [author preset](config.json) uses BF16, 1280 × 832 pixels, 30 FlowMatch Euler
steps and guidance 3.5. The text encoders, transformer and VAE run on the
A100 in turn.

```sh
bash tianyi/models/strangerzone_flux_sketch_smudge_author/run.sh \
    --prompt 'Sketch Smudge, a stone bridge over a stream' --seed 42 --output /outputs/sketch.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts unchanged and CPU seeds 42–141.
The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_sketch_smudge_author
```
