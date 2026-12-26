# FLUX.2 Klein Base 4B NVFP4 on MLU590

FLUX.2 Klein Base 4B edits a source image from a text instruction. The workflow scales the reference to one megapixel with nearest-exact interpolation and uses Euler, 20 steps, CFG 5, and CPU-seeded noise. The NVFP4 transformer uses BF16 compute on MLU590.

The launcher downloads the pinned [transformer](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4b-nvfp4/tree/e655535fb8c2c148b47308cfa559a86a73273d55), [Qwen 3 4B text encoder](https://huggingface.co/Comfy-Org/flux2-klein-4b/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965), and [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a). Sign in to Hugging Face if the checkpoint requires access.

Example input · [castle.jpg](../../../models/flux2_klein_base_4b_nvfp4_edit/castle.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/flux2_klein_base_4b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_base_4b_nvfp4_edit
```

Evaluation downloads the ImgEdit benchmark, runs 50 edits, and writes the Judge results under `outputs/flux2_klein_base_4b_nvfp4_edit/imgedit50-mlu590/`.
