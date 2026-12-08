# HuggingNFT CryptoPunks on MetaX C500

CryptoPunks uses the authors' Lightweight GAN to generate 128 × 128 RGB
pixel avatars. Both platforms use batches of 32 and draw each
256-dimensional latent from a separately seeded CUDA generator.
[Hugging Face checkpoint](https://huggingface.co/huggingnft/cryptopunks/tree/009f3dd9148d7878c259a1a76a8568250551a962)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
bash tianyi/platforms/MUXI_C500/huggingnft_cryptopunks/run.sh \
  --seed 42 --output-dir /outputs/cryptopunks
```

## Evaluation

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model huggingnft_cryptopunks
```

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares
10,000 generated avatars with 49,859 public CC0 Nouns images. The
cross-collection FID was **195.01971** on C500 and **195.03451** on A100.
