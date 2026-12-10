# Keras WGAN Molecular Graphs

Generate graphs on one NVIDIA A100 from a float32 NumPy array with shape `(N, 64)`. The output stores the predicted atom and bond class indices for each graph. [Keras example](https://keras.io/examples/generative/wgan-graphs/) · [Checkpoint](https://huggingface.co/keras-io/wgan-molecular-graphs/tree/899ab70c2cd8580bafd3bc1a6ef3f2d88f3e66b5)

Example input · [latent-example.npy](latent-example.npy)

```bash
bash scripts/run_a100.sh a100-cu124-tensorflow220 python -m tianyi.models.wgan_molecular_graphs.infer \
    --latents /workspace/tianyi/models/wgan_molecular_graphs/latent-example.npy --output /outputs/graphs.npz
```

The archived evaluation scored **0.786** RDKit validity. [Evaluation](../../../evaluation/wgan_molecular_graphs/README.md)
