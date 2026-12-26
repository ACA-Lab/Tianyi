# DucHaiten AIart on MLU590

[DucHaiten AIart](https://huggingface.co/DucHaiten/DucHaitenAIart/tree/6610784a2ca1a19fc06479ce13853e4a7a3f2687) is a Stable Diffusion model for stylized illustrations.
The [shared configuration](../../../models/duchaiten_aiart/config.json) adds `masterpiece, best quality` to the prompt and uses the author's negative prompt.

## Inference

The first run downloads the Diffusers components, including the bundled VAE.
The pipeline loads them in FP16 and switches to FP32 for generation.
It produces a 512 × 512 image with 20 DPM++ 2S Ancestral Karras steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/duchaiten_aiart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/duchaiten_aiart/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/) uses the first 100 prompts and seeds 42–141. A CPU generator supplies the initial noise and the 19 later noise draws on both platforms.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model duchaiten_aiart
```
