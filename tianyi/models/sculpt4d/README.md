# Sculpt4D

Generate a mesh sequence from a temporally ordered image sequence. Use RGBA
frames to supply the foreground mask. The launcher downloads Sculpt4D,
Hunyuan3D-2.1 and DINOv2 from Hugging Face and uses one A100.

Example input · [rotating-cube](rotating-cube/)

```bash
tianyi/models/sculpt4d/run.sh \
    --input-dir /workspace/tianyi/models/sculpt4d/rotating-cube --output-dir /outputs/meshes --seed 42
```

[Model and usage](https://huggingface.co/TencentARC/Sculpt4D) ·
[MV4DBench evaluation](../../../evaluation/mv4dbench_sculpt4d/)
