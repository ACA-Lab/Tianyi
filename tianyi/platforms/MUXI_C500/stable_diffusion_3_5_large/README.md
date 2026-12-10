# Stable Diffusion 3.5 Large on MetaX C500

Stable Diffusion 3.5 Large generates images from text using a diffusion transformer, two CLIP encoders, and a T5 encoder. Both platforms load the same FP16 checkpoint and use 1024 × 1024 images, 28 Flow Match Euler steps with shift 3, guidance 4.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. Accept the model terms on Hugging Face so the launcher can download the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Stability AI checkpoint](https://huggingface.co/stabilityai/stable-diffusion-3.5-large/tree/ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f)

```sh
bash tianyi/platforms/MUXI_C500/stable_diffusion_3_5_large/run.sh \
  --prompt 'a photo of a bench under a maple tree' --seed 42 --output /outputs/bench.png
```

## Evaluation

The first 100 GenEval prompts scored **0.92500** on C500 and **0.90000** on A100 in the archived acceptance run. The full 553-prompt GenEval run scored **0.706315** on C500 and **0.705048** on A100. The archive also reports C500 CLIPScore means of **28.2480** on 1,632 PartiPrompts and **26.7097** on 5,000 COCO captions. [GenEval](../../../../evaluation/geneval/README.md) · [PartiPrompts](../../../../evaluation/partiprompts/README.md) · [COCO captions](../../../../evaluation/coco_caption/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_large
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_large --full
python3 -m evaluation.partiprompts.evaluate_MUXIC500
python3 -m evaluation.coco_caption.evaluate_MUXIC500
```
