# Archfey Anime on MetaX C500

[Archfey Anime](https://huggingface.co/alvdansen/archfey_anime/tree/d0781106c0b245de3527dfe63e73897c4672290b)
is an anime style LoRA for [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).
The [A100 settings](../../../models/archfey_anime/config.json) use adapter
scale 1, FP16 weights, 20 Euler steps and guidance 5 at 768 × 768. C500
reconstructs the initial noise from the seed before the scheduler scales it.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads the
base model from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/archfey_anime/run.sh \
  --prompt 'a moonlit clearing in a forest' --seed 42 --output /outputs/forest.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 official
prompts with seeds 42–141. The CPU detector evaluates the generated images and
reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model archfey_anime
```
