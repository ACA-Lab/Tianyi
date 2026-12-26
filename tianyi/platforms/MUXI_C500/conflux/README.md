# ConFlux on MetaX C500

ConFlux generates synthetic 3D chest CT volumes from structured conditions.
Both platforms use the author pipeline with the same flow sampler, 50 steps
and BF16 VAE decoding. The output is a 216 × 176 × 200 float32 array, in XYZ
order, with intensities in HU divided by 1000.
[Author pipeline](https://huggingface.co/spaces/mxvp/conflux-chest-ct-demo/tree/f5efb35ab2a212c3806c45642a0d7c5cafb23e6e) · [Gated weights](https://huggingface.co/gevaertlab/conflux)

## Inference

Build the shared C500 image and select the allocated render node. Accept the
weight repository's access terms on Hugging Face and set `HF_TOKEN` for the
first download. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/conflux/run.sh \
  --finding 'Pleural effusion' --sex M --age 60-69 --kernel Br40f \
  --seed 42 --output-dir /outputs/conflux
```

## Evaluation

Both platforms compare 100 synthetic volumes with 100 public LIDC-IDRI
volumes. The evaluator reports the mean of the axial, coronal and sagittal
Inception-v3 FIDs. The archived means were 111.458297 on C500 and 109.524285
on A100. [LIDC-IDRI evaluation](../../../../evaluation/conflux_lidc/README.md)

```sh
python3 -m evaluation.conflux_lidc.evaluate_MUXIC500
```
