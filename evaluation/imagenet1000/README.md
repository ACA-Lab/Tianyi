# ImageNet class-balanced validation

```bash
python -m evaluation.clean_fid.evaluate --model lightningdit_xl_64ep
```

The evaluation uses one generated image and the first validation row in
source order for each of 1,000 ImageNet classes. Generated classes 0–999 use
seeds 42–1041. The scorer uses ImageNet Inception-v3 pool features with
299 × 299 bilinear preprocessing, FID with covariance regularization, and
full-sample cubic KID.
[Validation dataset](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256/tree/1bd0400450249a7fe90c0aece37d0d03e7ea956a)

Scores describe this class-balanced subset.
