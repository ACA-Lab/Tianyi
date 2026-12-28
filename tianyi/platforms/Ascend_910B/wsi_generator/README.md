# WSI Generator on Ascend 910B

The first run downloads the [DDPM checkpoint](https://huggingface.co/kaveh/wsi_generator). Each 256 × 256 patch uses 250 steps and seed `42 + position`.

```bash
bash tianyi/platforms/Ascend_910B/wsi_generator/run.sh --count 4 --output-dir /outputs/wsi
```

Generate 10,000 patches on four NPUs and compute FID and KID on CPU against the 7,180 images in [CRC-VAL-HE-7K](https://zenodo.org/records/1214456). Add `--score-only` to reuse existing patches.

```bash
NPU_ID=0,1,2,3 python3 -m evaluation.wsi_crc_fid.evaluate_ascend910b
```
