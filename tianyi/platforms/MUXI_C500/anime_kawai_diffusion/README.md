# Anime Kawai Diffusion on MetaX C500

Anime Kawai Diffusion is a Stable Diffusion checkpoint for anime illustrations. Both platforms use the same published weights with an FP16 U-Net and text encoder and an FP32 VAE.
The shared pipeline uses 512 × 512 images, 50 DEIS steps, guidance 7.5 and CPU-generated noise.
[Published checkpoint](https://huggingface.co/Ojimi/anime-kawai-diffusion/tree/2ed4e298263fa0cae5c0778e6aac303ad907503f)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/anime_kawai_diffusion/run.sh \
  --prompt 'an anime illustration of a girl in a garden' --seed 42 \
  --output /outputs/anime_kawai_diffusion/garden.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.725** and A100 scored **0.73125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_kawai_diffusion
```
