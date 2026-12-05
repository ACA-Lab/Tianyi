# StdGEN

Generate a refined GLB from a transparent front-view image on one A100. The launcher runs canonicalization in BF16, six-view generation, SLRM and the author's `--no_decompose` refinement. It downloads the pinned StdGEN checkpoint and the SAM refinement weights. [Official code](https://github.com/hyz317/StdGEN) · [Model weights](https://huggingface.co/hyz317/StdGEN)

```bash
tianyi/models/stdgen/run.sh --image /workspace/front.png --seed 43
```

[Broadside evaluation](../../../evaluation/stdgen_broadside/)
