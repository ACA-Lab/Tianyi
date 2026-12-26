# Waifu-Inpaint-XL on MetaX C500

Waifu-Inpaint-XL edits an image using an SDXL inpainting pipeline. The runner pairs the original RGB image with a white mask of the same size, allowing edits anywhere in the frame. It uses FP16, 768 × 768 output, 28 Euler steps, guidance 5.0 and strength 0.9999. The C500 launcher enables the MACA random number mode used to match the seeded A100 runs. [Model weights](https://huggingface.co/ShinoharaHare/Waifu-Inpaint-XL/tree/a33e08f2ce957d0bd9974edddbe70fcd9b8f1680)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. Accept the model terms on Hugging Face and provide `HF_TOKEN` with read access. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/waifu_inpaint_xl/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/waifu_inpaint_xl/run.sh \
  --image /workspace/tianyi/models/waifu_inpaint_xl/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The same ImgEdit Judge scored the 50 C500 edits **0.392** and the A100 edits **0.402**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model waifu_inpaint_xl --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model waifu_inpaint_xl --phase generate
```

Share or copy `outputs/waifu_inpaint_xl/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model waifu_inpaint_xl --phase score --a100-judge
```
