# HuggingNFT CryptoSkulls on MetaX C500

CryptoSkulls is a Lightweight GAN checkpoint for 256 × 256 RGB skull avatars. The generator samples a latent vector for each image and takes no text prompt. The runner downloads the authors' checkpoint and configuration, then uses the same FP32 precision, batch size of 32, and per-image seed as A100. [Hugging Face checkpoint](https://huggingface.co/huggingnft/cryptoskulls/tree/24eb420cbc0e8a87956aefbcd3ab43c32fc56fad)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. This command writes a PNG and its seed manifest under `outputs/cryptoskulls`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_cryptoskulls/run.sh --seed 42 --output-dir /outputs/cryptoskulls
```

The evaluation compares 10,000 native images with 49,859 CC0 Nouns images resized to 256 × 256. It computes FID and KID from the same pool3 features as the A100 reference. The archived FID was 174.882359 on C500 and 174.866675 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cryptoskulls
```
