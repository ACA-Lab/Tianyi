# FLUX Monochrome Manga on MLU590

[FLUX Monochrome Manga](https://huggingface.co/dataautogpt3/FLUX-MonochromeManga/tree/0f2f63222df9a59f96344a0240ef35d13e9dd1fd) is a FLUX.1-dev transformer fine-tuned for black-and-white manga. The launcher downloads the pinned transformer from Hugging Face and the FLUX.1-dev components from ModelScope. It uses BF16, 768 × 768 output, 25 FlowMatch Euler steps, guidance 3.5 and CPU-seeded noise. The text encoders, transformer and VAE move to MLU590 in turn for inference.

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_monochrome_manga/run.sh --prompt 'black-and-white manga panel of a fox by a mountain lake' --seed 42 --output /outputs/fox.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_monochrome_manga
```

The 100-prompt GenEval scores were 0.95000 on MLU590 and 0.97500 on A100.
