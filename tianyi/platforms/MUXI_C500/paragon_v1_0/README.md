# Paragon v1.0 on MetaX C500

Paragon v1.0 is a Stable Diffusion checkpoint for generating realistic images. The C500 launcher shares the A100 FP16 pipeline. Both platforms use 512 × 512 output, 30 Euler Ancestral steps, guidance 7.0, CLIP skip 2, and a seeded CUDA generator. C500 uses MACA's A100-compatible random generation. [Published checkpoint](https://huggingface.co/SG161222/Paragon_V1.0/tree/a14527663e4c65e4af9095008a9973db1b23d2f5)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/paragon_v1_0/run.sh \
  --prompt 'a photo of a bicycle on a cobblestone street' \
  --seed 42 --output /outputs/bicycle.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.74375** on C500 and **0.76875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model paragon_v1_0
```
