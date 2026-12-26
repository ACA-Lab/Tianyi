# Z-Image De-Turbo on MetaX C500

Z-Image De-Turbo generates images from text prompts. It uses the De-Turbo
transformer with the Z-Image-Turbo text encoder, tokenizer, VAE and scheduler.
The shared A100 configuration uses BF16, 512 × 512 images, 24 steps,
guidance 2.5 and a CPU generator.
[Model weights](https://huggingface.co/ostris/Z-Image-De-Turbo/tree/9da355082d6374634080361054e712a08cc54af1) ·
[Base weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The
inference script downloads the checkpoints from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/z_image_de_turbo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the same first
100 prompts and seeds 42–141 as A100. Both platforms scored 0.95, with
80 of 80 single-object and 18 of 20 two-object images correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_de_turbo
```
