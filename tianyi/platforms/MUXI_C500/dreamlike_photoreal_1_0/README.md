# Dreamlike Photoreal 1.0 on MetaX C500

Dreamlike Photoreal 1.0 generates photographic images from text. C500 reuses the A100 FP16 pipeline and performs VAE decoder GroupNorm arithmetic in FP32 before returning FP16 activations. Both platforms use 512 × 512 output, 20 DDIM steps, guidance 7.5, and no negative prompt. C500 uses MACA's A100-compatible CUDA generator. [Published checkpoint](https://huggingface.co/dreamlike-art/dreamlike-photoreal-1.0/tree/16ce9084bcc3688f687f7292536dd1a9d292bed6)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dreamlike_photoreal_1_0/run.sh \
  --prompt 'a photograph of a lighthouse on a foggy coast' \
  --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.56250** on C500 and **0.53750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_photoreal_1_0
```
