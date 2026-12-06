# En3D human animation

Export the example avatar with the SwingDancing motion using the [En3D animation tools](https://github.com/menyifang/En3D) and Blender 3.1.2. The launcher uses the shared CUDA 12.4 image. Skeleton generation and export run on CPU. The example assets download from the pinned [Hugging Face snapshot](https://huggingface.co/dylanebert/En3D-human-animation).

```bash
tianyi/models/en3d_animation/run.sh --output outputs/en3d/swing_dancing.glb
```

See the [export evaluation](../../../evaluation/en3d_animation/) for the reference GLB structure.
