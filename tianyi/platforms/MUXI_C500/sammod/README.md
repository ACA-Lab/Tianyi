# Sammod on MetaX C500

Sammod is a Stable Diffusion model for text-to-image generation. C500 and A100 use the same FP16 pipeline to generate 512 × 512 images with 25 PNDM steps, guidance 7.5, the same negative prompt, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/jinofcoolnes/sammod/tree/79620ff04b240bc3b2331d22b32dcf0d4e64db40)

```sh
bash tianyi/platforms/MUXI_C500/sammod/run.sh \
  --prompt 'a drawing of a boat on a quiet lake' --seed 42 --output /outputs/boat.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.70000** on C500 and **0.73125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sammod
```
