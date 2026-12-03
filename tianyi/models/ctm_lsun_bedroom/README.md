# CTM LSUN Bedroom

Sony's Consistency Trajectory Model generates 256 × 256 bedroom images from seeded noise. The 31,000-step EMA checkpoint uses FP16 FlashAttention and one step of the exact sampler. [Checkpoint](https://huggingface.co/Sony/ctm-lsun-bedroom/tree/a2f7bafc6c245a31bed9d45c6b1ce84c61ce3220) · [Sampler](https://github.com/sony/ctm/tree/f034847c62532d79939adbe76af9ff33b9d6783d)

```sh
bash tianyi/models/ctm_lsun_bedroom/run.sh --seed 42 --count 1 --output-dir /outputs/ctm_lsun_bedroom
python3 evaluation/clean_fid/evaluate.py --model ctm_lsun_bedroom
```

Run `M001897-lsun-bedroom-ctm-kid-01` generated 100 images on one A100, one per seed from 42 to 141. Clean-FID used the 300 JPEGs from the LSUN bedroom validation LMDB and extracted features on one A100 in batches of 32. With NumPy seed 42 and 100 subsets of 100, KID was **0.0021519663628472357** and FID was **73.29738800623807**. [Evaluation](../../../evaluation/clean_fid/README.md)
