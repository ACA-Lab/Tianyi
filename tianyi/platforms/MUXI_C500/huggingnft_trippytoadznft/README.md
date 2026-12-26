# HuggingNFT TrippyToadz on MetaX C500

TrippyToadz generates unconditional 256×256 RGB images with the authors' Lightweight GAN. Both platforms use batches of 32 and draw each 256-dimensional latent from a separately seeded CUDA generator. [Hugging Face checkpoint](https://huggingface.co/huggingnft/trippytoadznft/tree/41a967dbf0c0f9e00495b728b1159e3dbb4498dd)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner saves each PNG and its seed in the output directory. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_trippytoadznft/run.sh --seed 42 --output-dir /outputs/trippytoadznft
```

The evaluation compares 10,000 generated images with 49,859 images from the independent CC0 Nouns collection. The archived FID was 323.290165 on C500 and 323.334523 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_trippytoadznft
```
