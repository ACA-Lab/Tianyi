# Apple SHARP

Predict a PLY scene of 3D Gaussians from one image. The checkpoint is downloaded from Hugging Face. [Model card](https://huggingface.co/apple/Sharp) · [ETH3D evaluation](../../../evaluation/eth3d_sharp/)

Example input · [castle.jpg](castle.jpg)

```sh
bash scripts/run_a100.sh a100-cu124-sharp python -m tianyi.models.apple_sharp.infer --image /workspace/tianyi/models/apple_sharp/castle.jpg --output /outputs/scene.ply
```

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. [Model license](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE_MODEL)
