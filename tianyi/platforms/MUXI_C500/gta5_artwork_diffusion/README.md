# GTA5 Artwork Diffusion

GTA5 Artwork Diffusion generates illustrations in the style of GTA5 artwork.
It uses the same public FP16 checkpoint and bundled VAE as A100. Both platforms
generate 512 × 512 images with 50 PNDM steps, guidance scale 7.5 and a seeded
CPU generator. The launcher downloads the model on first use.
[Published weights](https://huggingface.co/ItsJayQz/GTA5_Artwork_Diffusion/tree/8b4167875f77619910ae583af3f8080ef9db8c5c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/gta5_artwork_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/gta5_artwork_diffusion/bench.png
```

GenEval scores the same 100 prompts as A100. The archived mean of the two
category accuracies was **0.6125** on C500 and **0.60625** on A100.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gta5_artwork_diffusion
```
