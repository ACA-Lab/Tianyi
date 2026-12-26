# Softserve Anime on MetaX C500

Softserve Anime is a LoRA for generating soft, anime-style illustrations with FLUX.1-dev.
The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [Softserve Anime adapter](https://huggingface.co/alvdansen/softserve_anime)
from Hugging Face.

## Inference

Use the shared `tianyi:muxic500` image and set `MUXI_RENDER_DEVICE` to your card's render node.
The [sampling settings](config.json) generate a 512 × 512 image
in 20 steps with guidance 3.5. Both platforms use BF16, model CPU offload and LoRA scale 1.0.

```sh
bash tianyi/platforms/MUXI_C500/softserve_anime/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/softserve_anime/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) with CPU seeds 42–141.
The launcher appends the author’s trigger, `sftsrv style illustration`, to each prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model softserve_anime
```
