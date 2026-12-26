# NASA universe distribution evaluation

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model fastgan_universe
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.nasa_universe.evaluate_MUXIC500
```

The evaluator downloads 45 frozen NASA observations at their original sizes. The [reference manifest](references.json) includes image credits and source URLs. Each of the 100 generated images uses seed 42 plus its zero-based position. [NASA media policy](https://www.nasa.gov/nasa-brand-center/images-and-media/)

Clean-FID 0.1.35 extracts Inception pool3 features on CPU in batches of eight. KID uses 100 subsets of 30 images from each set with NumPy seed 20261109. This small-set score describes image distributions.
