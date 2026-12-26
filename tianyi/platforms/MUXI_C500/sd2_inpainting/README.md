# Stable Diffusion 2 inpainting on MetaX C500

Stable Diffusion 2 fills a masked region using a text instruction. This launcher supplies a full-frame white mask and uses the FP16 Diffusers checkpoint shared with A100. The pipeline samples at 512 × 512 with the PNDM scheduler. [Model weights](https://huggingface.co/sd2-community/stable-diffusion-2-inpainting/tree/5f74973cbb64c8568780732c17f43eb269d63a0d)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/sd2_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd2_inpainting/run.sh \
  --image /workspace/tianyi/models/sd2_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd2_inpainting --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd2_inpainting --phase generate
```

Share or copy `outputs/sd2_inpainting/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd2_inpainting --phase score --a100-judge
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) evaluates all 50 edited images against their sources and instructions. The accepted C500 outputs scored **0.452** with the original Judge.
