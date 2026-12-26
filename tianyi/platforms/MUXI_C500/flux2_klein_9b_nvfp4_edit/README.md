# FLUX.2 Klein 9B NVFP4 on MetaX C500

FLUX.2 Klein 9B NVFP4 edits a reference image from a text instruction. The shared A100 workflow scales the reference to one megapixel with nearest-exact interpolation, then samples in BF16 with four Euler steps, CFG 1 and CPU-seeded noise. [NVFP4 checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-nvfp4/tree/fc37b45e6c3a8c525b92c1c304a4411f97b37d90) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. Accept the checkpoint terms on Hugging Face and set `HF_TOKEN` before the first run. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux2_klein_9b_nvfp4_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_9b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_9b_nvfp4_edit
```

The accepted C500 run scored **0.822** on the same 50 samples as A100, which scored **0.786**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
