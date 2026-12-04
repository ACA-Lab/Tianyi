# Pepper&Carrot AnyLine

Generate the 50 frozen lineart maps from the original *Pepper&Carrot* pages by David Revoy. AnyLine runs on CPU with the manga-line merge at resolution 1280. A separate color page supplies the character reference. [Source pages](https://huggingface.co/datasets/sagnik-mukherjee/codex-opencomic-dev/tree/fcf1207c1ff12543872de8cc2d146a4aadfc1f22) · [CC BY 4.0 attribution](https://www.peppercarrot.com/en/article/license/)

```sh
python3 -m evaluation.peppercarrot_lineart.evaluate --model klein_refcontrol_lineart
```

The ImgEdit Judge scores the lineart map, color reference and generated image in that order. Archived run M002068-edit-02 scored 50 outputs, averaging **2.29/5 (0.458)**. [ImgEdit Judge](../imgedit/)
