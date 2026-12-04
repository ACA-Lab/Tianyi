# ObjectVGGT Dora-5 relative rotation

The archived run selected the first five matching Level 1 mesh filenames in the pinned Dora benchmark archive. Each mesh is normalized by bounding box and rendered from four fixed cameras at 512 × 512 with neutral gray material. The render poses supply the ground truth for the 30 relative camera rotation pairs. [Dora benchmark release](https://huggingface.co/datasets/aruichen/Dora-bench-256/tree/72153f7578d8a0c33d8bf97e65c233e99feab57f) · [Frozen mesh selection](../dora_triposf/fixtures.json)

```bash
scripts/run_a100.sh a100-cu124-dora-render python -m evaluation.dora_object_vggt.evaluate prepare --work-dir /outputs/object_vggt_dora5
GPU_ID=0 tianyi/models/object_vggt/run.sh --requests /outputs/object_vggt_dora5/requests.json
scripts/run_a100.sh a100-cu124-py310-cpu python -m evaluation.dora_object_vggt.evaluate score --work-dir /outputs/object_vggt_dora5
```

The score is the fraction of pairs below 15° geodesic rotation error. The archived result was **25/30**, with mean error **9.33479095072851°**. This is a five-object diagnostic on synthetic views.
