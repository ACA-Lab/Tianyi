# FFusionXL BASE on MetaX C500

FFusionXL BASE is an SDXL checkpoint for text-to-image generation. Both platforms load the same FP16 Diffusers components and decode with the full VAE in FP32. They generate 768 × 768 images with 20 Euler Ancestral steps, guidance 7.0, and the same negative prompt. C500 uses MACA's A100-compatible CUDA generator. [Published checkpoint](https://huggingface.co/FFusion/FFusionXL-BASE/tree/bef1f5e1dc758a3c0d2a4191b7646ef015a9284e)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned model files from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/ffusion_xl_base/run.sh \
  --prompt 'a photograph of a bookstore on a rainy street' \
  --seed 42 --output /outputs/bookstore.png
```

## Evaluation

GenEval uses the first 100 prompts and GPU seeds 42–141. Both platforms scored **0.89375** with the same decision on every image. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ffusion_xl_base
```
