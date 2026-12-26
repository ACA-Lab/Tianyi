# CRC-VAL-HE-7K

The evaluation generates 10,000 patches using seeds 42–10041. It downloads the official 7,180 validation patches from Zenodo, converts them to RGB, and resizes them to 256 × 256 with bicubic interpolation. FID and KID use InceptionV3 pool3 features. KID draws 100 subsets of 1,000 patches with seed 42. [CRC-VAL-HE-7K](https://zenodo.org/records/1214456)

On MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated card's render node. The evaluator runs generation on one card and scores the outputs on CPU.

```bash
python3 -m evaluation.wsi_crc_fid.evaluate_MUXIC500
```

On A100, the archived run used four GPUs for generation.

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.wsi_crc_fid.evaluate
```

Both commands accept `--score-only` to reuse the generated patches. The archived C500 FID was 130.6293 and KID was 0.08100. The archived A100 FID was 130.6303 and KID was 0.08100. The model's training data is undisclosed.
