# LBM Relighting on MLU590

[Jasper AI's Latent Bridge Matching model](https://huggingface.co/jasperai/LBM_relighting/tree/9bd5091f1768acac248528738c11c064cdc83b9c)
uses the background of a composite image to relight its foreground. It accepts
an image and runs one BF16 sampling step at the author's aspect bucket. The
runner downloads the checkpoint and its pinned SDXL VAE and scheduler.

Example input · [composite.jpg](../../../models/lbm_relighting/composite.jpg)

```sh
bash tianyi/platforms/MLU_590/lbm_relighting/run.sh \
  --image /workspace/tianyi/models/lbm_relighting/composite.jpg --seed 42 \
  --output /outputs/relit.png
```

ImgEdit runs on 50 original images. The Judge receives the edit instruction
for each image when it scores the output.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model lbm_relighting
```
