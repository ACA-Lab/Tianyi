# FLUX.2 Klein 9B NVFP4 on MLU590

FLUX.2 Klein 9B edits a source image from a text instruction. The workflow scales the reference to one megapixel using nearest-exact interpolation and samples with Euler, four steps, and CFG 1. The NVFP4 transformer and the FP8-mixed Qwen text encoder use BF16 compute on MLU590.

Use a Hugging Face account with access to the [checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-nvfp4/tree/fc37b45e6c3a8c525b92c1c304a4411f97b37d90). The launcher also downloads the [text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) and [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a).

Example input · [castle.jpg](../../../models/flux2_klein_9b_nvfp4_edit/castle.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/flux2_klein_9b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_9b_nvfp4_edit
```

The evaluation runs the 50 ImgEdit cases and writes Judge results under `outputs/flux2_klein_9b_nvfp4_edit/imgedit50-mlu590/`.
