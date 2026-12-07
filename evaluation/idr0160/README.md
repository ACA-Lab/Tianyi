# IDR0160 DDPM evaluation

```sh
# NVIDIA A100
GPU_ID=0 python3 evaluation/idr0160/evaluate.py

# MetaX C500 with MUXI_RENDER_DEVICE set to the allocated render node
python3 -m evaluation.idr0160.evaluate_MUXIC500
```

Generate 100 images with seeds 42–141, then score them on CPU against 100 fixed fields from IDR0160 screenA. The evaluator downloads the 300 CC0 source TIFFs and crops them at native resolution. Channels 4, 2 and 1 map to RGB, with the frozen global p0.5–p99.9 stretch per channel. [Fixture](fixtures.json) · [IDR0160](https://idr.openmicroscopy.org/study/idr0160/)

Clean-FID 0.1.35 extracts the Inception pool3 features. The KID score uses 100 subsets of 50 images from each set with seed 20261109. The auxiliary FID uses all 100 images from each set. These are exploratory distribution scores. The model card does not identify its specific IDR training studies.
