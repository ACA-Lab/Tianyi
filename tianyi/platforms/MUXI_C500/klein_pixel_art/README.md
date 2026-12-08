# Pixel Art LoRA for FLUX.2 Klein 4B on MetaX C500

This adapter turns a text prompt into a pixel-art image. Both platforms merge the same 86 LoRA updates at scale 1 with FP32 accumulation, then run FP16 denoising and FP32 VAE decoding. The sampler generates 512 × 512 images in 50 steps with a seeded CPU generator. The launchers pass the archived guidance value of 7.5, and the distilled checkpoint uses its built-in guidance. [Pixel Art adapter](https://huggingface.co/Limbicnation/pixel-art-lora/tree/0ac8e5c3400af68228811edc324721e25fc26777) · [Klein 4B weights](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B/files?Revision=a6e056113f18cb00eb3d9639b5c67fe60c32dd80)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the pinned base and adapter. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/klein_pixel_art/run.sh \
  --prompt 'a pixel-art bench under a tree' --seed 42 --output /outputs/bench.png
```

## Evaluation

The evaluator scores object presence and counts on the 100 fixed GenEval prompts. C500 and A100 both scored **0.87500**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model klein_pixel_art
```
