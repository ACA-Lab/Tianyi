# PixelWave FLUX.1-dev 03

PixelWave is a FLUX.1-dev fine-tune for text-to-image generation. The [BF16 checkpoint](https://huggingface.co/mikeyandfriends/PixelWave_FLUX.1-dev_03/tree/0da454d0c56e707e0b30b0581f1ff8596afef08c) runs with the author's DPM++ 2M preset at 1024 × 1024, SGM Uniform, 30 steps, and FLUX guidance 3.5. The [ComfyUI workflow](workflow.json) runs on both A100 and MLU590. Accept the FLUX.1-dev terms on Hugging Face and set `HF_TOKEN` before downloading the VAE.

## Inference

```sh
bash tianyi/models/pixelwave_flux_dev_03/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## GenEval

Use the same workflow for the first 100 prompts with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model pixelwave_flux_dev_03
```
