# Wikimedia event portraits

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model ncsnpp_ffhq_256
```

With the shared C500 image built, set `MUXI_RENDER_DEVICE` to the allocated render node and run the evaluation for your model. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500 --model ncsnpp_ffhq_256
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500 --model r3gan_ffhq64
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500 --model r3gan_ffhq256
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500 --model neon_edm_ffhq
```

[NCSN++ FFHQ 256](../../tianyi/platforms/MUXI_C500/ncsnpp_ffhq_256/README.md) uses seeds 42–141 and extracts features in batches of eight. The reference images come from public events. Identity overlap with FFHQ is unknown.

The evaluator downloads the frozen Wikimedia thumbnails and applies each recorded crop box before resizing to 256 × 256 with OpenCV area interpolation. The [reference manifest](references.json) includes the source pages, authors, and licenses.

Clean-FID 0.1.35 extracts Inception pool3 features on CPU. NCSN++ and R3GAN use full-sample KID on 100 generated images and 63 reference crops. Neon uses 100 subsets of 50 images drawn from each of its 63-image sets and also reports FID. The reference set is a small collection of public-event portraits dated 2023–2024 according to Wikimedia metadata.

[R3GAN FFHQ 256](../../tianyi/platforms/MUXI_C500/r3gan_ffhq256/README.md) uses seeds 42–141 and batches of eight for feature extraction. Full-sample KID on these crops was 0.047638 on C500 and 0.047397 on A100.
