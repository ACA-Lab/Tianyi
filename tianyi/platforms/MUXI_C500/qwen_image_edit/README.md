# Qwen Image Edit on MetaX C500

Qwen Image Edit modifies an input image from a text instruction. C500 uses the A100 model configuration with the same BF16 weights, full RGB input, 50 sampling steps and true CFG 4. The pipeline derives output dimensions from the input. The first run downloads the pinned [Qwen checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE`.

Example input · [castle.jpg](../../../models/qwen_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_edit/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit --phase generate
```

Share or copy `outputs/qwen_image_edit/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit --phase score --a100-judge
```

[ImgEdit50](../../../../evaluation/imgedit/README.md) uses the same source images, instructions, seeds and Judge settings as the A100 evaluation. The accepted C500 images scored **0.762** with the original Judge on A100.
