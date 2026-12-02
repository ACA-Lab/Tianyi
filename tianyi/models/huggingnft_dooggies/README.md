# huggingnft/dooggies

M000863 generates unconditional 256 × 256 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/dooggies/tree/47e0f2f29e6839f79ba6858c581e01d0d4460f9d) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_dooggies/run.sh --seed 42 --output-dir /outputs/huggingnft_dooggies
python3 evaluation/nouns/evaluate.py --model huggingnft_dooggies
```

Run `M000863-nouns-cross-collection-fid-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 256 × 256 feature canvas. The primary FID was **248.4357076841672**. Auxiliary KID was **0.3374949496778284 ± 0.0031980552813715138** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
