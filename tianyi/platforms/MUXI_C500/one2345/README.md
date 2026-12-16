# One-2-3-45 on MetaX C500

[One-2-3-45](https://github.com/One-2-3-45/One-2-3-45) reconstructs a colored mesh from a single object photo. The pipeline downloads the [model checkpoints](https://huggingface.co/One-2-3-45/code) on first use.

## Inference

Place the photo at `inputs/object.png` and run the shared C500 image from the repository root.

~~~sh
TIANYI_ASSET_DIR="$PWD/inputs" bash tianyi/platforms/MUXI_C500/one2345/run.sh \
  --image /assets/object.png --seed 42 --output-dir /outputs/one2345
~~~

Zero123-XL generates eight principal views in 75 DDIM steps and 32 auxiliary views in 50 steps. Both stages use guidance 3. SparseNeuS exports `outputs/one2345/mesh.ply` at grid resolution 128.

## Evaluation

Run the [three-object GSO evaluation](../../../../evaluation/one2345_gso/README.md) with seeds 42–44.

~~~sh
python3 -m evaluation.one2345_gso.evaluate_MUXIC500
~~~
