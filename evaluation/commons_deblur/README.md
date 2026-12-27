# All-in-focus restoration on Wikimedia Commons

The 50 selected Commons thumbnails are distributed by their named authors under CC BY-SA 4.0. The source pages, authors, exact retrieval URLs and SHA-256 digests are recorded in `photos.json`. At runtime the author’s zero-long-side resize aligns both dimensions upward to multiples of 16, using Lanczos. Tianyi derives a blurred input from the resulting clean reference with Pillow Gaussian blur at radius 8. The image derivatives retain the source license. [Image credits](photos.json) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Generation receives the blurred photo, the fixed instruction “a sharp photo with everything in focus” and seeds 42–91. The Judge sees the blurred photo, clean reference and generated restoration in order. The archived run used ImgEdit’s standard attribute-adjustment rubric, which describes two images and does not label the extra reference. The evaluator preserves that wording and three-image order. [Judge and scoring](../imgedit/README.md)

## MetaX C500

[Genfocus on C500](../../tianyi/platforms/MUXI_C500/genfocus_deblur/README.md) runs the full K=0 generation and the three-image ImgEdit Judge assessment.

```sh
python3 -m evaluation.commons_deblur.evaluate_MUXIC500 --model genfocus_deblur
```

## Ascend 910B

Run [Genfocus deblurNet](../../tianyi/platforms/Ascend_910B/genfocus_deblur/) and the ImgEdit Judge on the same 50 pairs.

```bash
python3 -m evaluation.commons_deblur.evaluate_ascend910b --model genfocus_deblur
```
