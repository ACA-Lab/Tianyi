# Bria FIBO Edit RMBG on MLU590

FIBO Edit RMBG predicts an alpha matte from an RGB image. The runner applies the matte at the source resolution and saves the foreground as an RGBA PNG. It also saves the original matte under `alpha_mattes/`. Both platforms use the author's fixed matte instruction, BF16 weights, 10 steps and guidance 1. [Weights and A100 settings](../../../models/fibo_edit_rmbg/README.md)

Example input · [portrait.jpg](../../../models/fibo_edit_rmbg/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/fibo_edit_rmbg/run.sh \
  --image /workspace/tianyi/models/fibo_edit_rmbg/portrait.jpg --seed 42 \
  --output /outputs/foreground.png
```

The ImgEdit Judge uses the original benchmark instructions to score the 50 foregrounds. [Dataset and scoring](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model fibo_edit_rmbg
```
