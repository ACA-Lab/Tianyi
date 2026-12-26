# Pepper&Carrot grayscale colorization

The fixed 50 pages are from *Pepper&Carrot* by David Revoy. The benchmark derives each grayscale PNG by converting the original JPEG to Pillow luminance and expanding it to RGB, without resizing. A separate color page, episode 3 page 3, supplies the same-character reference for every request. The source work is available under CC BY 4.0. [Public dataset revision](https://huggingface.co/datasets/sagnik-mukherjee/codex-opencomic-dev/tree/fcf1207c1ff12543872de8cc2d146a4aadfc1f22) · [David Revoy’s license and attribution](https://www.peppercarrot.com/en/article/license/)

The model’s two input images are also supplied to the Judge at their original resolution, followed by the generated result. The rubric specializes the ImgEdit replacement dimensions for colorization, preserving the layout and characters. The normalized score divides the 50-item mean by five. [Judge and scoring](../imgedit/README.md)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.peppercarrot_color.evaluate_MUXIC500 --model klein_manga_colorization
```
