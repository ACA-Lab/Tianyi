# Apple SDXL Base on MLU590

Apple's Core ML model card links to the original SDXL Base 1.0 weights. This entry runs those pinned Diffusers weights in FP16, with FP32 VAE decoding and the SDXL invisible watermarker. It uses 1024 × 1024 pixels, 30 Euler steps and guidance 7.5. [Apple model card](https://huggingface.co/apple/coreml-stable-diffusion-xl-base) · [Weights and settings](../../../models/apple_sdxl_base_cuda/config.json)

```sh
tianyi/platforms/MLU_590/apple_sdxl_base_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model apple_sdxl_base_cuda
```

The 100-prompt [GenEval](../../../../evaluation/geneval/README.md) archive scored 0.875 on both platforms. The MLU sampler uses the same Philox approximation as SDXL Wrong LoRA for the initial FP16 noise.
