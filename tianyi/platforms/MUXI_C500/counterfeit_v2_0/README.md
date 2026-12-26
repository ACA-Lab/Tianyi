# Counterfeit v2.0 on MetaX C500

Counterfeit v2.0 is a Stable Diffusion checkpoint for anime-style illustrations. C500 reuses the A100 pipeline and the published Diffusers components in FP16. Both platforms generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/gsdf/Counterfeit-V2.0/tree/8bcd697e7e6e5f5455fe647b74752c4df8b286be)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/counterfeit_v2_0/run.sh \
  --prompt 'an anime illustration of a market at dusk' --seed 42 --output /outputs/market.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.66875** on C500 and **0.68750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_v2_0
```
