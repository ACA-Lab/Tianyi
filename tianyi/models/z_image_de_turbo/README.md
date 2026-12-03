# Z-Image De-Turbo

Load the De-Turbo transformer’s two Diffusers shards with the Z-Image-Turbo text encoder, tokenizer, VAE and scheduler. The BF16 pipeline uses model CPU offload on one A100. The benchmark generated 512 × 512 images at 24 steps and guidance 2.5 with a CPU generator. [Model](https://huggingface.co/ostris/Z-Image-De-Turbo/tree/9da355082d6374634080361054e712a08cc54af1) · [Configuration](config.json)

```sh
bash tianyi/models/z_image_de_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_de_turbo/bench.png
```

GenEval accepted 80/80 single-object images and 18/20 two-object images across 100 prompts. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_de_turbo
```
