# Ghibli Characters FLUX LoRA on MetaX C500

[Ghibli Characters](https://huggingface.co/alvarobartt/ghibli-characters-flux-lora/tree/ed846114c71efc525e7f5a51e274dc976bb970a8)
is a FLUX.1-dev LoRA for illustrated characters. The author uses
`Ghibli style` at the start of custom prompts.

## Inference

Build the shared image from the repository root on a MetaX host with
`mx-model-adapter:3.5.3`. Set `MUXI_RENDER_DEVICE` to your card's render node.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
~~~

The first run
downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

The BF16 pipeline uses model CPU offload and LoRA strength 1.0. The
[author's example](https://huggingface.co/alvarobartt/ghibli-characters-flux-lora/blob/ed846114c71efc525e7f5a51e274dc976bb970a8/README.md)
uses 30 steps at 1024 × 768 with guidance 3.5.

```sh
bash tianyi/platforms/MUXI_C500/ghibli_characters_flux_lora/run.sh \
  --prompt 'Ghibli style young gardener with a straw hat watering flowers at dawn' \
  --seed 42 --output /outputs/ghibli_characters_flux_lora/gardener.png
```

## Evaluation

Generate one image for each of the first 100 unmodified GenEval prompts
with seeds 42–141. See the [GenEval instructions](../../../../evaluation/geneval/MUXI_C500.md#ghibli-characters-flux-lora-on-metax-c500)
for the matching A100 settings and CPU scoring commands. With the author’s
30-step settings, A100 scored 0.84375 and C500 scored 0.81875. The detector
gave the same verdict for 99 of the 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ghibli_characters_flux_lora
```
