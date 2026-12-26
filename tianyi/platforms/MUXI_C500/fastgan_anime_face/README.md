# FastGAN Few-Shot Anime Face on MetaX C500

HugGAN’s FastGAN checkpoint generates 1024 × 1024 anime portraits from Gaussian noise. Both platforms use FP32, a batch of one, and the same seed schedule. The launcher downloads the [model weights](https://huggingface.co/huggan/fastgan-few-shot-anime-face) from Hugging Face.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/fastgan_anime_face/run.sh --seed 42 --output-dir /outputs/fastgan_anime_face
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) resizes 100 generated portraits to 64 × 64 and compares them with 1,000 frozen [HugGAN Anime Faces](https://huggingface.co/datasets/huggan/anime-faces) images. The archived FID was 220.1549 on C500 and 219.8579 on A100.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model fastgan_anime_face
```
