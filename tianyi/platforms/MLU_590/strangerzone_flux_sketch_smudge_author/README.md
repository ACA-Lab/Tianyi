# FLUX Sketch Smudge LoRA on MLU590

[Sketch Smudge](https://huggingface.co/strangerzonehf/Flux-Sketch-Smudge-LoRA/tree/85e533b721630e176782e4f76c748ba2cea70d66)
draws pencil outlines and soft graphite shadows on paper. Start the prompt with
`Sketch Smudge` to use the style. The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root.

The [author preset](../../../models/strangerzone_flux_sketch_smudge_author/config.json) uses BF16, 1280 × 832 pixels, 30 FlowMatch Euler
steps and guidance 3.5. The text encoders, transformer and VAE run on the
MLU590 in turn.

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_sketch_smudge_author/run.sh \
    --prompt 'Sketch Smudge, a stone bridge over a stream' --seed 42 --output /outputs/sketch.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts unchanged and CPU seeds 42–141.
The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_sketch_smudge_author
```
