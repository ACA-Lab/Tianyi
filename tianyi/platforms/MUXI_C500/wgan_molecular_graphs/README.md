# WGAN molecular graphs on MetaX C500

The molecular graph WGAN generates atom and bond categories from
64-dimensional latent vectors. The C500 launcher loads the same TensorFlow
SavedModel as the A100 launcher and runs its dense layers in FP32.
[Published weights](https://huggingface.co/keras-io/wgan-molecular-graphs/tree/899ab70c2cd8580bafd3bc1a6ef3f2d88f3e66b5)

Build the shared C500 image and select a render node with `MUXI_RENDER_DEVICE`.
Supply a NumPy array of shape `(N, 64)` with dtype `float32`.

```sh
TIANYI_ASSET_DIR=/path/to/latents bash tianyi/platforms/MUXI_C500/wgan_molecular_graphs/run.sh \
  --latents /assets/latents.npy --output /outputs/graphs.npz
```

The evaluator generates 1,000 fixed latent vectors and scores the resulting
graphs with RDKit. Both platforms produced 786 valid graphs.
[Evaluation](../../../../evaluation/wgan_molecular_graphs/README.md)

```sh
python3 -m evaluation.wgan_molecular_graphs.evaluate_MUXIC500
```
