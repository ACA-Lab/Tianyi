# Playground v2 512px Base on MetaX C500

[Playground v2 Base](https://huggingface.co/playgroundai/playground-v2-512px-base/tree/c89d27faa6c9c6cf393dbec85dd7df4a34f5399a)
generates 512 × 512 images from text using SDXL. It uses the checkpoint's
Euler ancestral scheduler with 50 steps, guidance 7.5, an empty negative
prompt and a seeded CPU generator. Both platforms load the model in FP16.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. From the repository
root, run the following command to download the weights and generate an image.

```sh
bash tianyi/platforms/MUXI_C500/playground_v2_512px_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with seeds 42–141. The mean of the two category accuracies was
**0.79375** on C500 and **0.7875** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model playground_v2_512px_base
```
