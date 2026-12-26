# SceneDreamer landscape evaluation

The evaluator compares five first frames with five [Wikimedia Commons
photographs](references.json). It computes unbiased polynomial KID from
torchvision Inception-v3 features. This small sample gives a high-variance
estimate. Lower values indicate closer image distributions.

## A100

```sh
python3 -m evaluation.scenedreamer_kid.evaluate
```

Keep the `seed42` through `seed46` directories in
`outputs/scenedreamer/commons_kid`. The terrain generator samples tree
positions and Voronoi sites independently of the render seed, so a new run
can produce different landscapes.

## MetaX C500

Copy `heightmap.npy`, `semanticmap.png` and `treemap.png` from each A100
seed directory to the same relative paths on the C500 host. The
[C500 runner](../../tianyi/platforms/MUXI_C500/scenedreamer/README.md)
uses these maps to construct each scene and render its own frame. It
downloads the reference photographs and computes KID on the CPU.

```sh
python3 -m evaluation.scenedreamer_kid.evaluate_MUXIC500 \
  --terrain-dir outputs/scenedreamer/commons_kid
```

Compare each C500 result with the A100 run that supplied its terrain.
Use `--score-only` to rescore existing C500 frames.
