# huggingnft/etherbears

M000864 generates unconditional 256 × 256 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/etherbears/tree/37ef575333a144ad86a35e019010a6e11a91fccf) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_etherbears/run.sh --seed 42 --output-dir /outputs/huggingnft_etherbears
python3 evaluation/nouns/evaluate.py --model huggingnft_etherbears
```

Run `M000864-nouns-cross-collection-fid-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 256 × 256 feature canvas. The primary FID was **126.1983881076035**. Auxiliary KID was **0.15752098534989012 ± 0.002575011129402184** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
