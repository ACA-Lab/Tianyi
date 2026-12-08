# Apple SD 1.4 on MetaX C500

This CUDA pipeline generates images from text using the CompVis Stable
Diffusion 1.4 weights linked by Apple's model card. Both platforms load the
same FP16 components and use 50 PNDM steps, guidance 7.5 and a CUDA seed to
generate 512 × 512 images.
[Apple model card](https://huggingface.co/apple/coreml-stable-diffusion-v1-4) ·
[Model weights](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4/files?Revision=efa30f2fa1e5c6a8ab652a9950eca66de4db953e)

Run inference from the repository root with the shared MUXI C500 image. The
first run downloads the pinned checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/apple_sd14_cuda/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. The mean
category accuracy was 0.65000 on A100 and 0.61875 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model apple_sd14_cuda
```
