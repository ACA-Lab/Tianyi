# Mutant Ape Yacht Club

```bash
python -m evaluation.clean_fid.evaluate --model ddpm_bored_apes_128
```

The A100 evaluation generates 100 images with seeds 42–141. The reference set
uses the first 100 MAYC rows, with row 18 excluded by perceptual deduplication.
References are resized to 128 × 128 RGB with bicubic interpolation. Clean-FID
0.1.35 computes FID and KID in clean mode. KID uses 100 subsets of 99 images.
[Dataset and image rights](https://huggingface.co/datasets/huggingnft/mutant-ape-yacht-club/tree/8495090e5604bf7070abe230cb59090e24ab25ae)

MAYC is a neighboring collection of ape avatars. FID and KID describe this
cross-collection comparison. The sample counts and possible overlap in the
training data limit how the scores can be interpreted.
