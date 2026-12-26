# UniDiffuser v1 on MetaX C500

UniDiffuser models the joint distribution of images and text. This example
generates an image from a caption. It downloads the [published weights](https://huggingface.co/thu-ml/unidiffuser-v1/tree/c70d4103763c0852ede8b83d9c5893e9846be7a2)
on first use and runs all five model components in FP16 with the [A100 sampling settings](../../../models/unidiffuser_v1/config.json)
on C500. Both platforms use a seeded CPU generator and 50 third-order
DPM-Solver++ steps at 512 × 512 with guidance 7.5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.

```sh
bash tianyi/platforms/MUXI_C500/unidiffuser_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval benchmark](../../../../evaluation/geneval/README.md) generates
one image per prompt with seeds 42–141 and scores the first 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unidiffuser_v1
```
