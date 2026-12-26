# FIBO Edit RMBG on MetaX C500

FIBO Edit RMBG removes a photo's background. It uses the author's fixed matte instruction, BF16, 10 denoising steps and guidance 1. The runner preserves the input RGB pixels and dimensions, writes an RGBA foreground, and saves the raw matte under `alpha_mattes/`. It downloads the same pinned ModelScope checkpoint as the A100 runner. [Model and license](https://huggingface.co/briaai/Fibo-Edit-RMBG) · [Checkpoint files](https://modelscope.cn/models/briaai/Fibo-Edit-RMBG/files?Revision=7587a2775b0763cead161cba02a2c2708d2b0d86)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait.jpg](../../../models/fibo_edit_rmbg/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/fibo_edit_rmbg/run.sh \
  --image /workspace/tianyi/models/fibo_edit_rmbg/portrait.jpg --seed 42 \
  --output /outputs/foreground.png
```

## Evaluation

The original ImgEdit Judge scores the foreground PNGs using the benchmark's edit instructions. It scored the 50 archived C500 outputs **0.372** and the A100 outputs **0.386**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model fibo_edit_rmbg
```
