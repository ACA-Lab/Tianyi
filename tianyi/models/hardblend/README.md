# HARDblend

[HARDblend](https://huggingface.co/theintuitiveye/HARDblend/tree/b06393eb67975446cfb26395fd1c4c6ee9b68ca4) is a Stable Diffusion 1.5 model for photorealistic portraits. The first run downloads the Diffusers components from Hugging Face, including the bundled VAE.

## Inference

The [author's demo](https://huggingface.co/spaces/theintuitiveye/HARDblend/blob/8a51625de2c8aca7ac1102d4a03e90ce1f63b92d/app.py) uses FP16, 25 DPM-Solver multistep updates and guidance 7.5 at 512 × 512.

```sh
bash tianyi/models/hardblend/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hardblend/bench.png
```

## GenEval

The evaluator runs the first 100 prompts with seeds 42 through 141 and an empty negative prompt.

```sh
python3 evaluation/geneval/evaluate.py --model hardblend
```
