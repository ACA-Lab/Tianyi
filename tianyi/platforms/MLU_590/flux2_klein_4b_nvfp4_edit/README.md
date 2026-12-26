# FLUX.2 Klein 4B NVFP4 on MLU590

FLUX.2 Klein 4B edits a source image from a text instruction. The workflow scales the reference to one megapixel with nearest-exact interpolation and uses Euler with four Flux2Scheduler steps and CFG 1. The transformer is stored in NVFP4 and runs in BF16 after dequantization.

The launcher downloads the [transformer](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-nvfp4/tree/1db2b2f776c24b76f1122e5f69ab1949fc620068), [text encoder and VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965).

Example input · [castle.jpg](../../../models/flux2_klein_4b_nvfp4_edit/castle.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/flux2_klein_4b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_4b_nvfp4_edit
```

ImgEdit runs 50 source images and writes the Judge results to `outputs/flux2_klein_4b_nvfp4_edit/imgedit50-mlu590/`.
