# Seashell polynomial KID

Both launchers generate 100 FastGAN images with seeds 42–141, download the same 12 iNaturalist reference photographs, and score the complete sets using Clean-FID Inception features on the CPU. The reference batch size is 4 and the generation batch size for scoring is 8. The output directory contains `metrics.json` and `features.npz`. [Photos and attribution](images.jsonl)

```sh
# NVIDIA A100
python3 -m evaluation.seashell_kid.evaluate

# MetaX C500 with MUXI_RENDER_DEVICE set to the allocated render node
python3 -m evaluation.seashell_kid.evaluate_MUXIC500
```

The 12 photographs form a small descriptive reference set. Framing and background influence the score alongside the shells.
