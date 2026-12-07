# HuggingNFT CryptoAdz on MetaX C500

CryptoAdz generates unconditional 128×128 RGB images with the authors' Lightweight GAN. Both platforms use batches of 32 and draw each 256-dimensional latent from a separately seeded CUDA generator. [Hugging Face checkpoint](https://huggingface.co/huggingnft/cryptoadz-by-gremplin/tree/4961183b1e0e1ba58f81233556a1c89b35c3cdb7)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner saves each PNG and its seed in the output directory. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_cryptoadz/run.sh --seed 42 --output-dir /outputs/cryptoadz
```

The evaluation compares 10,000 generated images with 49,859 images from the independent CC0 Nouns collection. The archived FID was 255.600437 on C500 and 255.677291 in the A100 reference. Replaying the A100 archive on the same CPU scorer gave 255.606644. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cryptoadz
```
