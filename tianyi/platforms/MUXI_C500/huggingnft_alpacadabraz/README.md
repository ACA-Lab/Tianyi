# HuggingNFT Alpacadabraz on MetaX C500

Alpacadabraz uses the authors' Lightweight GAN to generate 128 × 128 RGB pixel-art avatars. It takes a random latent vector and generates an image without a text prompt. The C500 runner uses the same FP32 generator and batch size of 32 as A100. It downloads the checkpoint and generator configuration on the first run. [Hugging Face checkpoint](https://huggingface.co/huggingnft/alpacadabraz/tree/be55d707be261b551024b10aea29f0af658ab1d9)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Generate one PNG and its seed manifest under `outputs/alpacadabraz` from the repository root. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_alpacadabraz/run.sh --seed 42 --output-dir /outputs/alpacadabraz
```

Evaluation generates 10,000 images with seeds 42 through 10,041. It compares them with the independent CC0 Nouns collection using FID and KID, with both collections resized to 32 × 32 before feature extraction. The archived FID was 158.935474 on C500 and 158.924001 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_alpacadabraz
```
