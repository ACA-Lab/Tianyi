# EimisSemiRealistic v1.0 on MLU590

[EimisSemiRealistic](https://huggingface.co/eimiss/EimisSemiRealistic/tree/843b45bf38c9fb56a402fc2b6843a79feb8b2a8a) is a Stable Diffusion 1.5 model for semi-realistic illustrations. The launcher downloads the checkpoint and loads its embedded CLIP weights. The loader reads the FP16 checkpoint, then switches the text encoder, denoiser and VAE to FP32. Inference follows the author's 896 × 768 example with 20 DPM++ 2S a Karras steps and guidance 8.

## Inference

```sh
bash tianyi/platforms/MLU_590/eimis_semi_realistic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/) uses the first 100 prompts and seeds 42–141. A seeded CPU generator draws the initial noise and each ancestral noise tensor in FP32.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model eimis_semi_realistic
```
