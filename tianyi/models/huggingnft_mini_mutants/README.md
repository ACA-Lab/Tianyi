# huggingnft/mini-mutants

M000866 generates unconditional 256 × 256 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/mini-mutants/tree/10e5e05cc8317b67f31080ecf6775c58b751d872) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_mini_mutants/run.sh --seed 42 --output-dir /outputs/huggingnft_mini_mutants
python3 evaluation/nouns/evaluate.py --model huggingnft_mini_mutants
```

Run `M000866-nouns-cross-collection-fid-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 256 × 256 feature canvas. The primary FID was **141.75258108835712**. Auxiliary KID was **0.17515658024227448 ± 0.003244631363712738** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
