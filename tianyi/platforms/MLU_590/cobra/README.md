# Cobra on MLU590

[Cobra](https://github.com/Zhuang2002/Cobra/tree/48d6168838e05fbb707f393441219069aa33733b) colors a line drawing using three reference pages. It retrieves six matching patches per query patch, runs PixArt for 10 denoising steps and refines the result at 1.5 times the input resolution.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and the [shared noise tables](../chronoedit_14b/README.md#inference). The first run downloads [Cobra](https://huggingface.co/JunhaoZhuang/Cobra) and [PixArt-XL](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS) from Hugging Face at the [pinned revisions](../../../models/cobra/config.json).

Put the line drawing and three color references in `outputs/`. Pass the drawing first.

```sh
bash tianyi/platforms/MLU_590/cobra/run.sh \
    --image /outputs/line.png /outputs/rose.jpg /outputs/green.jpg /outputs/violet.jpg \
    --seed 42 --output /outputs/colorized.png
```

## Evaluation

```sh
python3 evaluation/cobra_colorization/evaluate_MLU590.py --model cobra
```

The benchmark downloads [Pepper&Carrot](https://www.peppercarrot.com/en/webcomics/index.html) pages by David Revoy and contributors (CC BY 4.0). It extracts 50 line drawings on CPU and pairs each with three pages from the same episode. Cobra and ImgEdit Judge run on MLU590 with seeds 42–91 for generation. The normalized mean was 0.630 on MLU590 and 0.614 on A100.
