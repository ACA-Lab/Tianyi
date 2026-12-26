# PixelWave FLUX.1-dev 03 on MLU590

PixelWave is a FLUX.1-dev fine-tune for text-to-image generation. Both platforms use the [BF16 checkpoint](https://huggingface.co/mikeyandfriends/PixelWave_FLUX.1-dev_03/tree/0da454d0c56e707e0b30b0581f1ff8596afef08c) and the same ComfyUI workflow at 1024 × 1024 with DPM++ 2M, SGM Uniform, 30 steps, and FLUX guidance 3.5.

```sh
bash tianyi/platforms/MLU_590/pixelwave_flux_dev_03/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixelwave_flux_dev_03
```

GenEval generates one image for each of the first 100 prompts and scores the same categories as the A100 evaluation. The runner also loads the fixed CLIP, T5 and VAE revisions listed in the shared configuration. [GenEval protocol](../../../../evaluation/geneval/README.md)
