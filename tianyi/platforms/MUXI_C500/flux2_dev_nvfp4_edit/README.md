# FLUX.2-dev-NVFP4 on MetaX C500

This FLUX.2 variant edits a reference image from a text instruction. The shared A100 workflow uses the source image to set the output dimensions, with 20 Euler steps, FLUX guidance 4 and CPU-seeded noise. ComfyUI loads the mixed NVFP4 checkpoint and runs the denoiser in BF16 on C500. [Checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-dev-NVFP4/tree/142b87e70bc3006937b7093d89ff287b5f59f071) · [FP8 Mistral encoder and VAE](https://huggingface.co/Comfy-Org/flux2-dev/tree/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the model files.

Example input · [castle.jpg](../../../models/flux2_dev_nvfp4_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_dev_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_dev_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev_nvfp4_edit --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev_nvfp4_edit --phase generate
```

Share or copy `outputs/flux2_dev_nvfp4_edit/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev_nvfp4_edit --phase score --a100-judge
```

The accepted C500 run scored **0.800** on the same 50 samples as A100, which scored **0.790**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
