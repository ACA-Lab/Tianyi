# FLUX Ghibli Cartoon LoRA on MLU590

[This LoRA](https://huggingface.co/strangerzonehf/Ghibli-Flux-Cartoon-LoRA/tree/0c85dfc42654cc2af03d25b2ae9a9cdeef4b9f96)
gives FLUX.1-dev images a hand-drawn cartoon style. Start the prompt with
`Ghibli Art` to use the style. The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

The [author preset](../../../models/strangerzone_flux_ghibli_cartoon_author/config.json) uses BF16, 1280 × 832 pixels, 30 FlowMatch Euler
steps and guidance 3.5. The text encoders, transformer and VAE move to the
MLU590 in turn.

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_ghibli_cartoon_author/run.sh \
    --prompt 'Ghibli Art, a coastal village at dusk' --seed 42 --output /outputs/village.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts unchanged and CPU seeds 42–141.
The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_ghibli_cartoon_author
```
