# SpatialEdit-16B

SpatialEdit uses the original 16B checkpoint and merged camera-edit LoRA. The
A100 route splits the DiT evenly across two GPUs, uses BF16 with PyTorch SDPA,
and runs 30 denoising steps at guidance scale 5. The author's 1024-base resize
buckets preserve the input aspect ratio class. Weights download from Hugging Face.

Example input · [mug.png](mug.png)

```bash
GPU_ID=0,1 bash tianyi/models/spatialedit_16b/run.sh --image /workspace/tianyi/models/spatialedit_16b/mug.png \
    --prompt "Rotate the object to show its front left side." --output outputs/edit.png
python3 -m evaluation.imgedit.evaluate --model spatialedit_16b
```

The archived `M000563-edit-07` run scored **3.69 / 5 = 0.738** over the fixed
[50-image ImgEdit subset](../../../evaluation/imgedit/README.md).

[Author code](https://github.com/EasonXiao-888/SpatialEdit/tree/8b0b3519e88a7f91213f8ad4cf079f8f27f1d91d) · [Weights](https://huggingface.co/EasonXiao-888/SpatialEdit-16B/tree/37c8c2ea0318ca034192a8bfd324b73f47a30a58)
