# huggingnft/cryptoskulls

M000861 generates unconditional 256 × 256 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/cryptoskulls/tree/24eb420cbc0e8a87956aefbcd3ab43c32fc56fad) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_cryptoskulls/run.sh --seed 42 --output-dir /outputs/huggingnft_cryptoskulls
python3 evaluation/nouns/evaluate.py --model huggingnft_cryptoskulls
```

Run `M000861-nouns-cross-collection-fid-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 256 × 256 feature canvas. The primary FID was **174.86667518712403**. Auxiliary KID was **0.2284062475327248 ± 0.002738778437213944** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
