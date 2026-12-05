# HairFastGAN Rapidata50

```bash
GPU_ID=0 python -m evaluation.hairfast_rapidata.evaluate --model hairfastgan
```

The evaluator retrieves ten licensed face crops from the [Rapidata photo shards](https://huggingface.co/datasets/Rapidata/multi-step-image-edit-identity-drift-human-feedback-benchmark), aligns them with the author's landmark model and reproduces the 50 archived face, shape and color triples. The source photo credits are written to `attribution.json`.

ImgEdit Judge scores prompt compliance, visual naturalness and physical detail on a five-point scale. The archived mean is **4.16 / 5 = 0.832** on this three-reference benchmark.
