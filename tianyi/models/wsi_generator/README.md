# WSI Generator

Generate 256×256 histology patches on one A100 using the CUDA 12.4 image. The [DDPM checkpoint](https://huggingface.co/kaveh/wsi_generator) downloads from Hugging Face. Inference uses 250 denoising steps and seed `42 + position`.

```bash
tianyi/models/wsi_generator/run.sh --count 4 --output-dir outputs/wsi_generator
```

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.wsi_crc_fid.evaluate
```

The evaluation generates 10,000 patches on four A100s and compares them with all 7,180 patches in [CRC-VAL-HE-7K](https://zenodo.org/records/1214456), the external colorectal histology validation set published by Kather et al. in 2018. References are resized to 256×256 with bicubic interpolation. PyTorch FID extracts InceptionV3 pool3 features. FID and KID measure patch distribution similarity. KID uses 100 subsets of 1,000 patches with seed 42.

Archived FID was 130.63025794676247 and KID was 0.08099778132471953. The model card does not specify its training set, so overlap with the validation set is unknown. Use `--score-only` to score existing outputs.
