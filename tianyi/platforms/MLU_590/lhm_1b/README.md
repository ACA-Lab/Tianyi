# LHM-1B

LHM reconstructs a human avatar from a single full-body image and exports 40,000
Gaussian splats as PLY. This entry uses the native 2,134-tensor
[LHM-1B checkpoint](https://huggingface.co/3DAIGC/LHM/tree/5730e2d4559091657c3cd3fe248ced49efb1607f)
with FP32 reconstruction on MLU590.

After obtaining the permissions described in the [LHM priors documentation](../../../models/lhm_priors.md),
prepare the author’s priors in the mounted cache.

```sh
LHM_SOURCE="${HF_HOME:-$HOME/.cache/huggingface}/tianyi/lhm/LHM" bash scripts/prepare_lhm.sh
```

Example input · [full-person.jpg](../../../models/lhm_1b/full-person.jpg)

```sh
bash tianyi/platforms/MLU_590/lhm_1b/run.sh \
  --image /workspace/tianyi/models/lhm_1b/full-person.jpg --output /outputs/lhm_1b.ply \
  --seed 42
```

The [HSRD evaluation](../../../../evaluation/hsrd_appearance/README.md)
compares the rendered front view with a separate scan of the same person.
It reports foreground CLIP cosine similarity.

```sh
python3 evaluation/hsrd_appearance/evaluate_MLU590.py --model lhm_1b
```
