# Merlin

[Merlin](https://github.com/StanfordMIMI/Merlin) embeds CT volumes and text. This entry point returns their cosine similarities using the contrastive checkpoint on one A100. The launcher uses the shared CUDA 12.4 image and fetches the checkpoint and Clinical-Longformer metadata from Hugging Face.

Example input · [synthetic-ct.nii.gz](synthetic-ct.nii.gz)

The bundled 3D CT phantom is a synthetic input for the inference example.

```bash
tianyi/models/merlin/run.sh --image /workspace/tianyi/models/merlin/synthetic-ct.nii.gz \
    --prompt "thoracic vertebrae" --output outputs/merlin/similarities.json
```

The optional `--center X Y Z` specifies a crop center in the resampled RAS voxel grid. See the [VerSe19 evaluation](../../../evaluation/verse19_merlin/) for the archived benchmark.
