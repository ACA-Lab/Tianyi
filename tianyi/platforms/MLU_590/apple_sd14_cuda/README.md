# Apple SD 1.4 on MLU590

Apple's Core ML model card links to the original CompVis Stable Diffusion 1.4 weights. The launcher loads those pinned Diffusers components in FP16 and runs 50 requested PNDM steps at 512 × 512 with guidance 7.5. The MLU entry uses native GroupNorm and a Philox approximation for the initial noise. [Model card](https://huggingface.co/apple/coreml-stable-diffusion-v1-4) · [Weights and settings](../../../models/apple_sd14_cuda/config.json)

```sh
tianyi/platforms/MLU_590/apple_sd14_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd14.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model apple_sd14_cuda
```

The 100-prompt [GenEval](../../../../evaluation/geneval/README.md) archive scored 0.65000 on A100 and 0.67500 on MLU590.
