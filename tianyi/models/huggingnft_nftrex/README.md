# huggingnft/nftrex

M000867 generates unconditional 1024 × 1024 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 1. [Model checkpoint](https://huggingface.co/huggingnft/nftrex/tree/9100d0f5f3c0f29f5b516e521394ac52598b080a) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_nftrex/run.sh --seed 42 --output-dir /outputs/huggingnft_nftrex
python3 evaluation/nouns/evaluate.py --model huggingnft_nftrex
```

Run `M000867-nouns-cross-collection-fid-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 256 × 256 feature canvas. The primary FID was **198.84497831034014**. Auxiliary KID was **0.2706835636404275 ± 0.00400654983197763** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
