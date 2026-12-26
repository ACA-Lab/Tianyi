# HuggingNFT Dooggies on MetaX C500

Dooggies generates 256 × 256 pixel-art dog avatars from random latent vectors. The C500 runner uses the same public Lightweight GAN checkpoint, FP32 precision, batch size of 32 and per-image seeds as A100. [Hugging Face checkpoint](https://huggingface.co/huggingnft/dooggies/tree/47e0f2f29e6839f79ba6858c581e01d0d4460f9d)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Generate one PNG from the repository root with the command below. The runner downloads the weights and saves the image and seed manifest under `outputs/dooggies`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_dooggies/run.sh --seed 42 --output-dir /outputs/dooggies
```

Evaluation compares 10,000 native 256 × 256 outputs with the 49,859 CC0 Nouns images using FID and KID. The archived FID was 248.403872 on C500 and 248.435708 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_dooggies
```
