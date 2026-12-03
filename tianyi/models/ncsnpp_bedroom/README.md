# NCSN++ LSUN Bedroom

The unconditional Score SDE VE sampler generates 256 × 256 bedroom images in FP32 using 2,000 steps and a CPU random generator per image. [Checkpoint](https://huggingface.co/google/ncsnpp-bedroom-256/tree/c62041310b619c4fd85b78865f91ceca135c3993)

```sh
bash tianyi/models/ncsnpp_bedroom/run.sh --seed 42 --count 1 --output-dir /outputs/ncsnpp_bedroom
python3 evaluation/clean_fid/evaluate.py --model ncsnpp_bedroom
```

Run `M000751-lsun-bedroom-kid-01` compared 100 outputs from seeds 42–141 with the 300 JPEGs from the LSUN bedroom validation LMDB. CPU Inception features used batches of 8. With NumPy seed 42 and 100 subsets of 100 images, KID was **0.009700636699021397** and FID was **87.90378579853919**. [Evaluation](../../../evaluation/clean_fid/README.md)
