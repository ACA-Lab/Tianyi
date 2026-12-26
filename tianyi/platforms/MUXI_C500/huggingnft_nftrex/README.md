# HuggingNFT NFTrex on MetaX C500

NFTrex generates unconditional 1024×1024 RGB images with the authors' Lightweight GAN. Both platforms use one image per batch and draw each 256-dimensional latent from a separately seeded CUDA generator. [Hugging Face checkpoint](https://huggingface.co/huggingnft/nftrex/tree/9100d0f5f3c0f29f5b516e521394ac52598b080a)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner saves each PNG and its seed in the output directory. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_nftrex/run.sh --seed 42 --output-dir /outputs/nftrex
```

The evaluation compares 10,000 generated images with 49,859 images from the independent CC0 Nouns collection. The archived FID was 198.848351 on C500 and 198.844978 on A100. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_nftrex
```
