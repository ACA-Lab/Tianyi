# DDPM Anime Faces 64 on MetaX C500

This unconditional DDPM generates 64 × 64 anime faces. The inference launcher downloads LittleNyima's FP32 checkpoint and runs the author's 1,000-step reverse sampler. Each output uses seed 42 plus its position by default. [Checkpoint and sampler](https://huggingface.co/LittleNyima/ddpm-anime-faces-64/tree/c950b469017adfc9597086c3b534ca345175d5a5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/ddpm_anime_faces_64/run.sh \
  --seed 42 --output-dir /outputs/ddpm_anime_faces_64
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generations with all 120 images from the pinned Few-Shot Anime Face split, resized to 64 × 64. It reports FID and KID. [Reference dataset](https://huggingface.co/datasets/huggan/few-shot-anime-face/tree/07ca20da8baf5a0e04029236a7d9de706e05966b)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpm_anime_faces_64
```
