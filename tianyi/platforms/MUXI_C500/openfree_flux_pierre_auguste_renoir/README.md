# FLUX Pierre-Auguste Renoir LoRA on MetaX C500

The Renoir LoRA gives FLUX.1-dev an impressionist painting style. Both platforms use BF16, model CPU offload, 20 Flow Match Euler steps, guidance 3.5 and a 256-token limit to generate 512 × 512 images. The C500 launcher uses MetaX's A100-compatible GPU random number mode. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Renoir adapter](https://huggingface.co/openfree/pierre-auguste-renoir/tree/6ee541bec52ca5bf1bbbe00c962523fdf5c3182c)

With the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) built and `MUXI_RENDER_DEVICE` set to the allocated render node, run:

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_pierre_auguste_renoir/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_pierre_auguste_renoir/bench.png
```

The 100-prompt [GenEval evaluation](../../../../evaluation/geneval/README.md) measures single-object and two-object accuracy. The archived mean was 0.8500 on C500 and 0.88125 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_pierre_auguste_renoir
```
