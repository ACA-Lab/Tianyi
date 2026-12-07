# Woolitize on MetaX C500

Woolitize is a Stable Diffusion 1.5 fine-tune that renders scenes in the style of knitted and felted wool. C500 and A100 use the same FP16 checkpoint, 512 × 512 resolution, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. The C500 implementation computes the qualified UNet convolutions in FP32 and returns their outputs in FP16.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Woolitize weights](https://huggingface.co/plasmo/woolitize-768sd1-5/tree/22c3655f77c6ac574a36ae2445c4432201cee9e1)

```sh
bash tianyi/platforms/MUXI_C500/woolitize/run.sh \
  --prompt 'a felted wool fox in a snowy forest' --seed 42 --output /outputs/fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.65625** on C500 and **0.63750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model woolitize
```
