# huggingnft/cryptopunks

M000860 generates unconditional 128 × 128 RGB images with the original HuggingNFT Lightweight GAN. Each sample uses a 256-dimensional CUDA normal latent. In the archived run, images were generated in batches of 32. [Model checkpoint](https://huggingface.co/huggingnft/cryptopunks/tree/009f3dd9148d7878c259a1a76a8568250551a962) · [Authors’ code](https://github.com/AlekseyKorshuk/huggingnft/tree/c70a36e07fc95f04b873860eca8f758274933f0e)

```sh
tianyi/models/huggingnft_cryptopunks/run.sh --seed 42 --output-dir /outputs/huggingnft_cryptopunks
python3 evaluation/nouns/evaluate.py --model huggingnft_cryptopunks
```

Run `M000860-nouns-cross-collection-fid-kid-10000-20261110` compared 10,000 generated images with 49,859 images from the independent CC0 Nouns collection on a 256 × 256 feature canvas. The primary FID was **195.034512162535**. Auxiliary KID was **0.2478770040915906 ± 0.0053068669854262705** (sample standard deviation over 100 subsets of 1,000). These figures describe the distance between collections. Overlap with the generator's training data has not been audited. [Nouns evaluation](../../../evaluation/nouns/README.md)
