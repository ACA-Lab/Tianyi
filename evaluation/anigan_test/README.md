# AniGAN face2anime

```bash
python -m evaluation.clean_fid.evaluate --model huggan_stylegan_animeface512
python -m evaluation.clean_fid.evaluate --model ruwwww_waifu_diffusion
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.anigan_test.evaluate_MUXIC500 --model huggan_stylegan_animeface512
```

The evaluation generates 100 anime faces with seeds 42–141. The reference
set samples 100 of the 898 anime faces in AniGAN's testA partition after sorting
the filenames, using NumPy RandomState seed 42. The evaluator reads the selected
entries from the authors' ZIP and computes PyTorch FID and cubic KID. KID uses
100 subsets of 80 images. Both platforms score the StyleGAN outputs on CPU. [Dataset and paper](https://github.com/bing-li-ai/AniGAN#datasets)

The scores describe a distribution comparison on this subset. Training corpus
overlap across the Danbooru snapshots has not been established.

## Few-shot Anime Face DDPM

```bash
python3 evaluation/anigan_test/evaluate.py --model fewshot_anime_face_ddpm
```

This evaluation uses all 898 anime faces from the AniGAN (2021) testA split, which matches the checkpoint's anime-face output domain. It generates 1,000 images with seeds 42–1041 in four 250-image shards with batches of four. The archived run used two A100s across the four shards, with one A100 per shard. This launcher runs the same shards sequentially on one A100. It fetches the testA byte ranges from the authors' ZIP and checks each reference against the archived manifest.

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher preserves the same shard and batch boundaries. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```bash
python3 -m evaluation.anigan_test.evaluate_MUXIC500
```

Both launchers score on the CPU using Inception batches of 32 and KID seed 42. KID uses 100 subsets of 400 images. The common CPU scorer measured FID 448.441338 on archived A100 outputs and 446.979619 on archived C500 outputs. The original A100 report recorded FID 448.529168 and KID 0.636290 ± 0.002928.

## Waifu Diffusion JiT on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/ruwwww_waifu_diffusion/README.md#inference).
The evaluator compares 100 generated faces with the 100 testA references
described above. It computes Inception features on CPU and draws 100 KID
subsets of 80 images with seed 42.

```sh
python3 -m evaluation.anigan_test.evaluate_MUXIC500 --model ruwwww_waifu_diffusion
```

C500 scored FID **214.1055** and KID **0.19526**. The A100 reference was
FID **213.0827** and KID **0.19598**. Both estimates have high variance
on this small sample.
