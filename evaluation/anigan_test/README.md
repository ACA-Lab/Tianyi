# AniGAN face2anime

```bash
python -m evaluation.clean_fid.evaluate --model huggan_stylegan_animeface512
python -m evaluation.clean_fid.evaluate --model ruwwww_waifu_diffusion
```

The A100 evaluation generates 100 anime faces with seeds 42–141. The reference
set samples 100 of the 898 anime faces in AniGAN's testA partition after sorting
the filenames, using NumPy RandomState seed 42. The evaluator reads the selected
entries from the authors' ZIP and computes PyTorch FID and cubic KID. KID uses
100 subsets of 80 images. [Dataset and paper](https://github.com/bing-li-ai/AniGAN#datasets)

The scores describe a distribution comparison on this subset. Training corpus
overlap across the Danbooru snapshots has not been established.
