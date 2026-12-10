# Isotropic3D

Optimize a 3D scene from one image on an A100. The launcher fetches the author's checkpoint and the LAION OpenCLIP encoder, then saves the RGB turntable and native checkpoints. [Official code](https://github.com/pkunliu/Isotropic3D) · [Weights](https://huggingface.co/pkunliu/Isotropic3D)

Example input · [mug.png](mug.png)

```bash
tianyi/models/isotropic3d/run.sh --image /workspace/tianyi/models/isotropic3d/mug.png --seed 42
```

[GSO evaluation](../../../evaluation/isotropic3d_gso/)
