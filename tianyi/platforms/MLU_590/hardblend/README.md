# HARDblend on MLU590

HARDblend is a Stable Diffusion 1.5 model for photorealistic portraits. The launcher downloads the [Diffusers weights](https://huggingface.co/theintuitiveye/HARDblend/tree/b06393eb67975446cfb26395fd1c4c6ee9b68ca4) and uses the same [configuration as A100](../../../models/hardblend/config.json).

## Inference

The model and bundled VAE run in FP16. The [author's demo](https://huggingface.co/spaces/theintuitiveye/HARDblend/blob/8a51625de2c8aca7ac1102d4a03e90ce1f63b92d/app.py) uses 25 DPM-Solver multistep updates at 512 × 512 with guidance 7.5. MLU590 builds the initial noise with the CUDA Philox sequence.

```sh
bash tianyi/platforms/MLU_590/hardblend/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hardblend/bench.png
```

## GenEval

The evaluator generates and scores 100 images on MLU590, using seeds 42 through 141 and an empty negative prompt.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hardblend
```
