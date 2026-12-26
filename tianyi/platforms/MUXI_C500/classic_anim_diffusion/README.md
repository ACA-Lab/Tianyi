# Classic Animation Diffusion on MetaX C500

Classic Animation Diffusion is a Stable Diffusion fine-tune for illustrations in a hand-drawn animation style. C500 and A100 use the same FP16 checkpoint and generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Classic Animation Diffusion weights](https://huggingface.co/nitrosocke/classic-anim-diffusion/tree/2a87c712e950fd8b77b2b702a8b707adddf5fa69)

```sh
bash tianyi/platforms/MUXI_C500/classic_anim_diffusion/run.sh \
  --prompt 'a hand-drawn animation still of a fox crossing a stream' --seed 42 --output /outputs/fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.57500** on C500 and **0.58125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model classic_anim_diffusion
```
