# HugGAN StyleGAN Anime Faces on MetaX C500

The [HugGAN checkpoint](https://huggingface.co/huggan/stylegan_animeface512) generates 512 × 512 anime faces from Gaussian noise. The launcher uses the same FP32 GenForce generator as A100, with truncation psi 0.7 over the first eight layers and randomized noise disabled.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/huggan_stylegan_animeface512/run.sh --seed 42 --output-dir /outputs/anime_faces
```

The [AniGAN evaluation](../../../../evaluation/anigan_test/README.md) compares 100 outputs from seeds 42–141 against 100 frozen anime faces from the authors’ test split. CPU scoring gave FID 276.5381 on archived C500 outputs and 276.5400 on archived A100 outputs.

```sh
python3 -m evaluation.anigan_test.evaluate_MUXIC500 --model huggan_stylegan_animeface512
```
