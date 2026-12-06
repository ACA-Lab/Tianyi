# ConFlux

ConFlux generates synthetic chest CT volumes from structured conditions. The CUDA 12.4 launcher uses the [author's headless pipeline](https://huggingface.co/spaces/mxvp/conflux-chest-ct-demo/tree/f5efb35ab2a212c3806c45642a0d7c5cafb23e6e) and downloads the [gated checkpoint](https://huggingface.co/gevaertlab/conflux) using your Hugging Face account. Set `HF_TOKEN` after accepting the model access terms.

```bash
GPU_ID=0 tianyi/models/conflux/run.sh --finding "Pleural effusion" \
    --sex M --age 60-69 --kernel Br40f --seed 42 --output-dir outputs/conflux
```

The output is a float32 NumPy volume in XYZ order, with intensities in HU divided by 1000. See the [LIDC-IDRI evaluation](../../../evaluation/conflux_lidc/).
