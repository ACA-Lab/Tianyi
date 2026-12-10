# Cobra line colorization

Cobra colorizes a line drawing from three contextual color references using the author's line checkpoint and PixArt-XL base. The A100 path uses 10 denoising steps, six retrieved patches per query patch and the native high-resolution decoder. [Author code](https://github.com/Zhuang2002/Cobra/tree/48d6168838e05fbb707f393441219069aa33733b) · [Weights and sampling](config.json)

Example inputs · [avatar-line.png](avatar-line.png) · [avatar-rose.jpg](avatar-rose.jpg) · [avatar-green.jpg](avatar-green.jpg) · [avatar-violet.jpg](avatar-violet.jpg)

```bash
bash tianyi/models/cobra/run.sh \
    --image /workspace/tianyi/models/cobra/avatar-line.png /workspace/tianyi/models/cobra/avatar-rose.jpg /workspace/tianyi/models/cobra/avatar-green.jpg /workspace/tianyi/models/cobra/avatar-violet.jpg \
    --output /outputs/colorized.png
python3 evaluation/cobra_colorization/evaluate.py --model cobra
```

The evaluation pairs 50 official Pepper&Carrot pages with three other pages from the same episode. The author’s line extractor runs on CPU before evaluation. ImgEdit Judge measures prompt compliance, visual naturalness, and physical and detail integrity. The archived mean was **3.07 / 5 = 0.614**.

Pepper&Carrot pages are by David Revoy and the contributors credited per episode, under CC BY 4.0. [Episode credits and source pages](https://www.peppercarrot.com/en/webcomics/index.html) · [Frozen input selection](../../../evaluation/cobra_colorization/pages.json)
