# huggingnft/cyberkongz

M000862 generates unconditional 256 × 256 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/cyberkongz/tree/87809a0e65e69a2d567f4a2041ad10b1278b09f6) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_cyberkongz/run.sh --seed 42 --output-dir /outputs/huggingnft_cyberkongz
python3 evaluation/nouns/evaluate.py --model huggingnft_cyberkongz
```

Run `M000862-nouns-cross-collection-fid-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 256 × 256 feature canvas. The primary FID was **253.3548767992449**. Auxiliary KID was **0.37202590677356406 ± 0.0034298640871007822** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
