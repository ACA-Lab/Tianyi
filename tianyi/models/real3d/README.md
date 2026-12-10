# Real3D

Reconstruct an OBJ mesh from one image on an A100. The launcher downloads the original Real3D checkpoint and its DINO configuration from Hugging Face. It preserves input alpha, pads the foreground to a gray square, and extracts a mesh using the archived 128³ grid and CPU marching cubes. [Real3D project](https://github.com/hwjiang1510/Real3D) · [Checkpoint](https://huggingface.co/hwjiang/Real3D) · [GSO3 evaluation](../../../evaluation/real3d_gso/)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/real3d/run.sh \
  --image /workspace/tianyi/models/real3d/mug.png --output /outputs/real3d.obj
```
