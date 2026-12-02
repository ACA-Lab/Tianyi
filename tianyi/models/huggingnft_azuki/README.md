# huggingnft/azuki

M000857 generates unconditional 256 × 256 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/azuki/tree/12cbc9a910eb7e68a2cc441014b18d8687c6c213) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_azuki/run.sh --seed 42 --output-dir /outputs/huggingnft_azuki
python3 evaluation/nouns/evaluate.py --model huggingnft_azuki
```

Run `M000857-nouns-cross-collection-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 32 × 32 feature canvas. The primary FID was **231.2242702448691**. Auxiliary KID was **0.2560127638869581 ± 0.0025701272789847704** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
