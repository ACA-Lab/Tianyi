# Processed CelebA KID

```sh
python3 evaluation/clean_fid/evaluate.py --model scoresdeve_ema_celeba64
```

```sh
python3 evaluation/celeba_kid/evaluate_MLU590.py --model scoresdeve_ema_celeba64
```

Generate 100 faces with seeds 42–141. The reference covers all 19,962 test PNGs in the author's processed CelebA dataset, preserved at their native 64 × 64 resolution and ordered by Parquet row. [Dataset and split](https://huggingface.co/datasets/eurecom-ds/processed_celeba/tree/b39a7051e70ee3f55d69952967b884acc647db39)

Clean-FID 0.1.35 extracts 2,048-dimensional Inception features in batches of 32. The A100 run scores on the GPU. The MLU590 run scores on CPU in the shared image, as in the accepted MLU run. Polynomial KID uses 100 subsets of 100 images per side with NumPy seed 42. The evaluator writes the feature matrices, subset indices and scores, and FID over the full sets. The original run does not establish that every reference face is absent from training.
