# LaikaDream dog image distribution

Generate 100 images with seeds 42 through 141 and evaluate them against the original 35 Wikimedia Commons dog crops.

```bash
python -m evaluation.laikadream_distribution.evaluate --archived-crop /path/to/002.png
```

Use `expanded_evaluation/reference/reviewed_reference/002.png` from the A100 archive `M001053-dog-expanded-fid-20261108`. The current thumbnail for that file has different pixels. The evaluator downloads the other 34 sources and checks every final crop against its recorded RGB hash. Source pages, authors, licenses and crop coordinates are listed in [the reference manifest](references.json).

The archived Clean-FID 0.1.35 metrics are **FID 335.4919131669** and **KID 0.1431414135**. The small reference set is concentrated in dog events. The scores describe this subset.
