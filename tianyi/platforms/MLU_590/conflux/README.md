# ConFlux on MLU590

ConFlux generates a synthetic chest CT volume from findings, sex, age group and reconstruction kernel. The MLU samples in FP32 and decodes in BF16. Rotary position embeddings use FP64 on the CPU.

## Inference

Accept the [checkpoint terms](https://huggingface.co/gevaertlab/conflux) and export `HF_TOKEN`. The first run downloads the chest CT weights for the [author's pipeline](https://huggingface.co/spaces/mxvp/conflux-chest-ct-demo/tree/f5efb35ab2a212c3806c45642a0d7c5cafb23e6e).

```sh
bash tianyi/platforms/MLU_590/conflux/run.sh --finding "Pleural effusion" \
    --sex M --age 60-69 --kernel Br40f --seed 42 --output-dir /outputs/conflux
```

The NumPy file contains a 216 × 176 × 200 volume in XYZ order. Multiply by 1,000 to recover Hounsfield units.

## Evaluation

```sh
python3 evaluation/conflux_lidc/evaluate_MLU590.py --model conflux
```

The evaluator downloads 100 [LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX) scans and generates 100 volumes with both cardiomegaly and pleural effusion, using seeds 42–141 and 50 steps. The shared CPU scorer takes 10 slices per plane per volume and reports axial, coronal and sagittal FID plus their mean in `outputs/conflux/lidc100-mlu590/metrics.json`.
