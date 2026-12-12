# Open Genmoji on MetaX C500

Open Genmoji draws emoji with the [Diverse Emoji LoRA](https://huggingface.co/EvanZhouDev/open-genmoji).
The launcher downloads the adapter and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The [configuration](config.json) uses the [LoRA author's native resolution](https://huggingface.co/caspersimon/Diverse-Emoji)
of 160 × 160 pixels. Inference runs in BF16 with model CPU offload, 20 steps
and guidance 3.5.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and include
`emoji` in a custom prompt to activate the style.

```sh
bash tianyi/platforms/MUXI_C500/open_genmoji/run.sh --prompt "emoji of a fox holding a sunflower" --output /outputs/fox.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 benchmark
prompts unchanged and seeds 42–141. The detector runs on the allocated card.
Both C500 and the A100 rerun scored **0.7875**. To reproduce that comparison,
use the same [160 × 160 configuration](config.json) for the A100 run.
The [original A100 configuration](../../../models/open_genmoji/config.json) uses 512 × 512.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_genmoji
```
