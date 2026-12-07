# AniFlatMix v2 on MetaX C500

AniFlatMix v2 is a Stable Diffusion checkpoint for flat-color anime illustrations. C500 and A100 use the same FP16 checkpoint and CLIP assets. Both generate 512 × 512 images with 20 PNDM steps, guidance 7.5, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint and loader assets on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [AniFlatMix v2 weights](https://huggingface.co/OedoSoldier/aniflatmix/tree/5ed6e29c8b9c4fe5a22fba4589ba11209b304a0d)

```sh
bash tianyi/platforms/MUXI_C500/aniflatmix_v2/run.sh \
  --prompt 'an anime illustration of a gardener holding a bouquet' --seed 42 --output /outputs/gardener.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.51250** on C500 and **0.52500** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aniflatmix_v2
```
