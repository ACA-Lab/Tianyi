# HuggingNFT CyberKongz on MetaX C500

CyberKongz is a Lightweight GAN checkpoint for generating 256 × 256 RGB pixel-art avatars. The runner downloads the authors' checkpoint and configuration. It uses the same FP32 generator and batches of 32 as A100, with a separate seeded latent for each image. [Hugging Face checkpoint](https://huggingface.co/huggingnft/cyberkongz/tree/87809a0e65e69a2d567f4a2041ad10b1278b09f6)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. This command writes one PNG and its seed manifest under `outputs/cyberkongz`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_cyberkongz/run.sh --seed 42 --output-dir /outputs/cyberkongz
```

The evaluation measures FID and KID on 10,000 generated images against the independent CC0 Nouns collection. It uses 256 × 256 input images and an Inception batch size of 64. The archived FID was 253.342177 on C500 and 253.354877 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cyberkongz
```
