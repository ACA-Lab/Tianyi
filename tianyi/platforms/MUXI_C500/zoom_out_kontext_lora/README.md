# Zoom Out Kontext LoRA on MetaX C500

Zoom Out extends the scene beyond the edges of a reference image. Both platforms use a 512 × 512 center crop, the BF16 FLUX.1 Kontext base, 20 denoising steps and guidance 3.5. The first run downloads the pinned [LoRA](https://huggingface.co/reverentelusarca/flux-kontext-zoom-out-lora/tree/e1129d8098e60a7b8be3b4bfb7186fdafe8bc4d6) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/zoom_out_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/zoom_out_kontext_lora/run.sh \
  --image /workspace/tianyi/models/zoom_out_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model zoom_out_kontext_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model zoom_out_kontext_lora --phase generate
```

Share or copy `outputs/zoom_out_kontext_lora/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model zoom_out_kontext_lora --phase score --a100-judge
```

The accepted C500 run scored **0.662** on the same 50 samples as A100, which scored **0.666**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
