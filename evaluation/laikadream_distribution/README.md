# LaikaDream v1 distribution evaluation

Run from the repository root. The script generates 100 dog images with seeds
42–141, downloads 35 Wikimedia Commons thumbnails and checks the RGB hash of
each 256 × 256 crop against the [reference list](references.json).

```bash
python3 -m evaluation.laikadream_distribution.evaluate
```

Clean-FID 0.1.35 writes FID and KID to `outputs/laikadream_v1/metrics.json`.
Use `--score-only` to reuse the images in `generated/`. To reproduce the
earlier reference set, pass `--archived-crop /path/to/002.png` with the
original crop of Lafayette Square.

## MetaX C500

After [setting up C500](../../tianyi/platforms/MUXI_C500/README.md#setup), run the same 100 seeds and 35 reference crops.

```sh
python3 -m evaluation.laikadream_distribution.evaluate_MUXIC500
```
