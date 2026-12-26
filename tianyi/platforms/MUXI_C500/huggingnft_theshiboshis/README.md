# HuggingNFT The Shiboshis on MetaX C500

The Shiboshis checkpoint uses Lightweight GAN to generate 128 × 128 RGB pixel-art dog avatars. The C500 entry point reuses the A100 generator and downloads the same public checkpoint. Both use FP32, a batch size of 32, and a separate seed for each image. [Hugging Face checkpoint](https://huggingface.co/huggingnft/theshiboshis/tree/dbac8d64f7a967254c2dd377e76c706249913dd3)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. This command writes a native PNG and its seed manifest under `outputs/theshiboshis`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_theshiboshis/run.sh --seed 42 --output-dir /outputs/theshiboshis
```

For evaluation, the scorer resizes 10,000 generated images to 256 × 256 with nearest-neighbour interpolation and compares them with the independent CC0 Nouns collection. Archived FID was 329.861300 on C500 and 329.873718 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_theshiboshis
```
