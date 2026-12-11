# Apple SD 2 Base on MLU590

Apple's Core ML model card links to Stability AI's Stable Diffusion 2 Base. This entry uses the pinned Diffusers checkpoint in FP16 and generates 512 × 512 images with 50 requested PNDM steps and guidance 7.5. [Model card](https://huggingface.co/apple/coreml-stable-diffusion-2-base) · [Weights and settings](../../../models/apple_sd2_base_cuda/config.json)

```sh
tianyi/platforms/MLU_590/apple_sd2_base_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd2.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model apple_sd2_base_cuda
```

The 100-prompt [GenEval](../../../../evaluation/geneval/README.md) scores were 0.66875 on A100 and 0.69375 on MLU590. The MLU sampler uses a Philox approximation for the first FP16 noise draw.
