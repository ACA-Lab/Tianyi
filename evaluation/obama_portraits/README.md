# Obama portraits

For C500, [select your assigned GPU](../../tianyi/platforms/MUXI_C500/README.md#setup) before running the evaluation.

```sh
GPU_ID=0 python3 -m evaluation.obama_portraits.evaluate
python3 -m evaluation.obama_portraits.evaluate_MUXIC500
```

The evaluation downloads the 53 public-domain originals and uses the crop boxes in [references.json](references.json). Generation uses seeds 42–94. Both launchers score on CPU. Clean-FID extracts 2048-dimensional Inception features using clean resizing. The primary score is cubic KID averaged over 100 random subsets of 30 images per group with NumPy seed 20261109. FID uses all 53 samples in each group.

The curated reference set is small. KID and FID describe image distributions. [Obama Presidential Library](https://www.obamalibrary.gov/photos-videos) · [National Archives](https://www.archives.gov/presidential-records/research/archived-white-house-websites)
