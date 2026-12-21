# Pepper&Carrot AnyLine

Generate the 50 frozen lineart maps from the original *Pepper&Carrot* pages by David Revoy. AnyLine runs on CPU with the manga-line merge at resolution 1280. A separate color page supplies the character reference. [Source pages](https://huggingface.co/datasets/sagnik-mukherjee/codex-opencomic-dev/tree/fcf1207c1ff12543872de8cc2d146a4aadfc1f22) · [CC BY 4.0 attribution](https://www.peppercarrot.com/en/article/license/)

```sh
python3 -m evaluation.peppercarrot_lineart.evaluate --model klein_refcontrol_lineart
```

The ImgEdit Judge scores the lineart map, color reference and generated image in that order. Archived run M002068-edit-02 scored 50 outputs, averaging **2.29/5 (0.458)**. [ImgEdit Judge](../imgedit/)

## MetaX C500

Use the [C500 inference setup](../../tianyi/platforms/MUXI_C500/klein_refcontrol_lineart/README.md#inference)
for generation. The A100 host uses the existing [CUDA 12.4 image](../../dockerfiles/README.md)
for CPU preprocessing and FlashAttention 2 scoring. Share the output
directory between hosts or copy it after each phase. The default directory
is `outputs/klein_refcontrol_lineart/peppercarrot_lineart50_muxic500`.

```sh
# A100 host, CPU only
python3 -m evaluation.peppercarrot_lineart.evaluate_MUXIC500 --model klein_refcontrol_lineart --phase prepare

# C500, seeds 42–91
python3 -m evaluation.peppercarrot_lineart.evaluate_MUXIC500 --model klein_refcontrol_lineart --phase generate

# A100
python3 -m evaluation.peppercarrot_lineart.evaluate_MUXIC500 --model klein_refcontrol_lineart --phase score
```

The Judge receives the lineart, color reference and generated page in that
order. Across 50 pages, the mean was 2.32/5 (0.464) for C500 and 2.29/5
(0.458) for A100.
