# Keras WGAN Molecular Graphs on MLU590

The [Keras WGAN](https://keras.io/examples/generative/wgan-graphs/) maps a
64-dimensional vector to atom and bond types. The runner downloads the
[SavedModel](https://huggingface.co/keras-io/wgan-molecular-graphs/tree/899ab70c2cd8580bafd3bc1a6ef3f2d88f3e66b5)
from Hugging Face and exports it to ONNX on the CPU. The generator runs on
one MLU590 with FP32 weights and TF32 matrix multiplication enabled.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
Save an `(N, 64)` float32 array as `outputs/latents.npy`, then run from the
repository root.

```bash
tianyi/platforms/MLU_590/wgan_molecular_graphs/run.sh \
    --latents /outputs/latents.npy --output /outputs/graphs.npz
```

The output contains `atom_ids` and `bond_ids` in input order.

## Evaluation

```bash
python3 evaluation/wgan_molecular_graphs/evaluate_MLU590.py --model wgan_molecular_graphs
```

The [evaluator](../../../../evaluation/wgan_molecular_graphs/README.md)
creates 1,000 latent vectors with seed 1008 and runs batches of 128.
RDKit checks each graph on the CPU. Both platforms produced 786 valid
graphs. The A100 run had 562 distinct valid graphs and MLU590 had 563.
