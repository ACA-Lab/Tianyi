# QuantFunc Nunchaku Qwen-Image-Edit-2511 on MetaX C500

[QuantFunc's INT4 transformer](https://huggingface.co/QuantFunc/Nunchaku-Qwen-Image-EDIT-2511/tree/4ca543a1e91db4183ee16fd5aa5950e0b02803e5)
edits a source image from a text instruction. It uses the BF16 encoders
and VAE from [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9).
C500 runs the rank-256 INT4 projections with Triton and resizes the
processor input on CPU with bicubic antialiasing.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to one assigned render node. The first run downloads both checkpoints. The
[A100 configuration](../../../models/quantfunc_nunchaku_qwen_image_edit_2511/config.json)
uses 40 steps, true CFG 4, guidance 1 and a single space as the negative prompt.

Example input · [castle.jpg](../../../models/quantfunc_nunchaku_qwen_image_edit_2511/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/quantfunc_nunchaku_qwen_image_edit_2511/run.sh \
  --image /workspace/tianyi/models/quantfunc_nunchaku_qwen_image_edit_2511/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/watercolor.png
```

## Evaluation

[ImgEdit-Bench](../../../../evaluation/imgedit/README.md) uses CPU seeds
42–91 and scores all 50 source and edited image pairs with ImgEdit Judge.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantfunc_nunchaku_qwen_image_edit_2511
```
