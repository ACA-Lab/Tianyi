# ShiratakiMix on MetaX C500

ShiratakiMix is a Stable Diffusion checkpoint for anime-style images. C500 and A100 use the same FP16 checkpoint and generate 512 × 512 images with 25 PNDM steps, guidance 7.5, and a seeded GPU generator. The shared configuration includes the negative prompt used for acceptance.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [ShiratakiMix weights](https://huggingface.co/Vsukiyaki/ShiratakiMix/tree/f79593d5456cfab34e3550f630fd65ead8687bcf)

```sh
bash tianyi/platforms/MUXI_C500/shirataki_mix/run.sh \
  --prompt 'an anime illustration of a bicycle beside a field of sunflowers' --seed 42 --output /outputs/sunflowers.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.59375** on C500 and **0.56875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shirataki_mix
```
