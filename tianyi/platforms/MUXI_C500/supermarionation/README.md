# Supermarionation on MetaX C500

Supermarionation is a Stable Diffusion checkpoint for text-to-image generation in a marionette style. Both platforms use the published FP16 components and generate 512 × 512 images with 50 PNDM steps, guidance 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/tuwonga/supermarionation/tree/316faa0805a4bbb9fd6fc4c7a6e00d0cbd21aa13)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/supermarionation/run.sh \
  --prompt 'A marionette on a theater stage' --seed 42 --output /outputs/supermarionation/stage.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.6125 on C500 and 0.5875 on A100 across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model supermarionation
```
