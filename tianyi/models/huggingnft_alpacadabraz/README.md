# huggingnft/alpacadabraz

M000856 generates unconditional 128 × 128 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/alpacadabraz/tree/be55d707be261b551024b10aea29f0af658ab1d9) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_alpacadabraz/run.sh --seed 42 --output-dir /outputs/huggingnft_alpacadabraz
python3 evaluation/nouns/evaluate.py --model huggingnft_alpacadabraz
```

Run `M000856-nouns-cross-collection-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 32 × 32 feature canvas. The primary FID was **158.92400080328525**. Auxiliary KID was **0.18282401942990417 ± 0.002192915255347567** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
