# HuggingNFT HapePrime on MetaX C500

HapePrime uses a Lightweight GAN to generate 256 × 256 RGB ape portraits. It takes a random latent vector for each image. The C500 runner downloads the same author checkpoint as A100 and keeps the FP32 generator, batch size of 32, and per-image seeds. [Hugging Face checkpoint](https://huggingface.co/huggingnft/hapeprime/tree/69cd7bb08beef1f509219010692481dc6e2cf4d4)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and run this command from the repository root. It saves the generated image and its seed manifest under `outputs/hapeprime`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_hapeprime/run.sh --seed 42 --output-dir /outputs/hapeprime
```

The evaluation generates 10,000 images and calculates FID and KID against the independent CC0 Nouns collection. Inception features are extracted from 256 × 256 inputs in batches of 64. Archived FID was 396.520183 on C500 and 396.526063 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_hapeprime
```
