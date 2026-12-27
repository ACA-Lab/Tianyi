# Keras WGAN Molecular Graphs on Ascend 910B

The [generator](https://huggingface.co/keras-io/wgan-molecular-graphs) takes a float32 NumPy array of shape `(N, 64)` and writes atom and bond indices to an NPZ file. Try the [example latent](../../../models/wgan_molecular_graphs/latent-example.npy).

```bash
bash tianyi/platforms/Ascend_910B/wgan_molecular_graphs/run.sh --latents /workspace/tianyi/models/wgan_molecular_graphs/latent-example.npy --output /outputs/graphs.npz
```

Measure RDKit validity and uniqueness on [1,000 fixed inputs](../../../../evaluation/wgan_molecular_graphs/protocol.json).

```bash
python3 -m evaluation.wgan_molecular_graphs.evaluate_ascend910b
```
