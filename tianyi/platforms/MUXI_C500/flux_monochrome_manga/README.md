# FLUX Monochrome Manga on MetaX C500

Monochrome Manga replaces the FLUX.1-dev transformer with a checkpoint fine-tuned for black-and-white manga. Both platforms use BF16 with model CPU offload, 25 Flow Match Euler steps, guidance 3.5 and a 512-token limit at 768 × 768. [FLUX.1-dev components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Manga checkpoint](https://huggingface.co/dataautogpt3/FLUX-MonochromeManga/tree/0f2f63222df9a59f96344a0240ef35d13e9dd1fd)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the checkpoint and its base components on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_monochrome_manga/run.sh \
  --prompt 'A quiet train station at night, monochrome manga' --seed 42 --output /outputs/flux_monochrome_manga/station.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.975 on both C500 and A100 across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_monochrome_manga
```
