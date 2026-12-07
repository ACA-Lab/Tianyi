# HuggingNFT Azuki on MetaX C500

Azuki is the authors' Lightweight GAN checkpoint for generating 256 × 256 RGB avatar illustrations. It generates an image from a 256-dimensional random latent vector without a text prompt. C500 and A100 use the same public checkpoint, FP32 generator, and generation batch size of 32. [Hugging Face checkpoint](https://huggingface.co/huggingnft/azuki/tree/12cbc9a910eb7e68a2cc441014b18d8687c6c213)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Run the command from the repository root to save a PNG and its seed manifest under `outputs/azuki`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_azuki/run.sh --seed 42 --output-dir /outputs/azuki
```

The evaluation generates 10,000 images with seeds 42 through 10,041 and compares them with the independent CC0 Nouns collection. Both collections are resized to 32 × 32 before computing FID and KID. Archived FID was 231.240670 on C500 and 231.224270 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_azuki
```
