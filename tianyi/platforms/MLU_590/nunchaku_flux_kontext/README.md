# Nunchaku FLUX.1 Kontext on MLU590

FLUX.1 Kontext edits a photo from a text instruction. This version runs the
[rank-32 INT4 transformer](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-kontext-dev/tree/70dff7728491f3016e256137e8f7d87812af0b4f)
on one MLU590 with BF16 text encoders and VAE. The launcher downloads the
[remaining components](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)
from ModelScope.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Kontext resizes the input to a
supported aspect ratio. The A100 preset uses 28 steps and guidance 2.5.

Example input · [castle.jpg](../../../models/nunchaku_flux_kontext/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/nunchaku_flux_kontext/run.sh \
  --image /workspace/tianyi/models/nunchaku_flux_kontext/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

ImgEdit downloads 50 single-turn edits and uses MLU seeds 42 through 91.
The judge scores each result on the three dimensions for its edit category.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model nunchaku_flux_kontext
```
