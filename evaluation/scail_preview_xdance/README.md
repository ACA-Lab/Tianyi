# SCAIL-Preview on X-Dance

The C500 evaluation runs the 15 frozen X-Dance pairs at 480 × 832, 33
frames, and 16 fps. VBench-I2V DINO subject consistency measures similarity
to the reference image and consistency between generated frames.
[X-Dance dataset](https://huggingface.co/datasets/MCG-NJU/X-Dance)

```sh
python3 -m evaluation.scail_preview_xdance.evaluate_MUXIC500
```

Use `--score-only` to score videos from an existing evaluation directory.
