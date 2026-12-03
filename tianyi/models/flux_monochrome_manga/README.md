# FLUX Monochrome Manga

Use the publisher’s `FLUX-DEV_MonochromeManga.safetensors` with the FLUX.1-dev text encoders and VAE on one A100. The archived run generated 768 × 768 images in BF16 with model CPU offload, using 25 steps, guidance 3.5 and a CPU generator. [Transformer](https://huggingface.co/dataautogpt3/FLUX-MonochromeManga/tree/0f2f63222df9a59f96344a0240ef35d13e9dd1fd) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_monochrome_manga/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_monochrome_manga/bench.png
```

GenEval accepted 80/80 single-object and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_monochrome_manga
```
