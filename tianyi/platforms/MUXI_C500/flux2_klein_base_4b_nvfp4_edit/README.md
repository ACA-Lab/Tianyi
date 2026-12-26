# FLUX.2 Klein Base 4B NVFP4 on MetaX C500

FLUX.2 Klein Base 4B NVFP4 edits a reference image from a text instruction. C500 uses the A100 ComfyUI workflow with BF16 sampling, 20 Euler steps, CFG 5 and CPU-seeded noise. The first run downloads the [NVFP4 checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4b-nvfp4/tree/e655535fb8c2c148b47308cfa559a86a73273d55), [text encoder](https://huggingface.co/Comfy-Org/flux2-klein-4b/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965) and [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux2_klein_base_4b_nvfp4_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_base_4b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_base_4b_nvfp4_edit
```

The accepted C500 run scored **0.726** on the same 50 samples as A100, which scored **0.718**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
