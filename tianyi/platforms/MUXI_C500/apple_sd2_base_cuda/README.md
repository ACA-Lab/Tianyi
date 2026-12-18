# Apple SD 2 Base on MetaX C500

The CUDA release generates 512 × 512 images from text using the Stable
Diffusion 2 Base weights linked by Apple's model card. The C500 launcher
uses the same FP16 weights, 50 PNDM steps and guidance 7.5 as A100. The
first run downloads the pinned Diffusers checkpoint from ModelScope.
C500 uses eager attention to preserve the CLIP causal mask.
[Apple model card](https://huggingface.co/apple/coreml-stable-diffusion-2-base) ·
[Model weights](https://modelscope.cn/models/stabilityai/stable-diffusion-2-base/files?Revision=c4e2bb9fddbe1322d995f6b0849eec93fd6fd010)

## Inference

Run inference from the repository root with the shared MUXI C500 image.

```sh
bash tianyi/platforms/MUXI_C500/apple_sd2_base_cuda/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Both platforms scored 0.66875 on the same 100 GenEval prompts and seeds.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model apple_sd2_base_cuda
```
