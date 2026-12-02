# LHM source and priors

Both LHM models use SMPL-X and FLAME. Obtain permission for your intended use from the respective providers before downloading the body models, correspondence files and software. [SMPL-X terms](https://smpl-x.is.tue.mpg.de/modellicense.html) · [FLAME](https://flame.is.tue.mpg.de/)

Once authorized, run this from the Tianyi repository root:

```sh
bash scripts/run_a100.sh a100-cu124-lhm bash scripts/prepare_lhm.sh
```

The script installs the pinned author code, the separate SMPL-X 0.1.28 package and the human-model files in your mounted Hugging Face cache under `tianyi/lhm/LHM`. It downloads the author's 18.8 GB prior archive, GFPGAN v1.3 and the supplemental 20,000-point file. Both reconstructions use the 40,000-point prior. [Author repository](https://github.com/aigc3d/LHM/tree/4f88aaeb3629249fbbddb4d0784a06962d9e1338) · [Author's prior release](https://huggingface.co/3DAIGC/LHM/tree/5730e2d4559091657c3cd3fe248ced49efb1607f) · [GFPGAN release](https://github.com/TencentARC/GFPGAN/releases/tag/v1.3.0) · [Archived prior file manifest](lhm_priors.json)

The image builds the 3D Gaussian rasterizer from the version used in the A100 runs. Its license covers research and evaluation. The build preserves the rasterizer, GLM, PyTorch3D and SAM 2 notices under `/usr/share/doc/lhm-native/`. [Rasterizer license](https://github.com/ashawkey/diff-gaussian-rasterization/blob/8829d14f814fccdaf840b7b0f3021a616583c0a1/LICENSE.md)
