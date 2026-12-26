# Qwen Image Edit MeiTu on MetaX C500

MeiTu edits an image from a text instruction using the FP8 Qwen Image Edit checkpoint and a four-step Lightning adapter. The original workflow fits the longer side to 1152 pixels and preserves the input aspect ratio before padding. The launcher downloads the pinned Hugging Face weights. [MeiTu checkpoint](https://huggingface.co/joyfox/Qwen-Image-Edit-MeiTu/tree/511dbfc6e1f1a9cab8fbb46c710b9d493bd7036c) · [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [portrait.jpg](../../../models/joyfox_qwen_meitu/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/joyfox_qwen_meitu/run.sh \
  --image /workspace/tianyi/models/joyfox_qwen_meitu/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_meitu --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_meitu --phase generate
```

Share or copy `outputs/joyfox_qwen_meitu/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyfox_qwen_meitu --phase score --a100-judge
```

The accepted C500 run scored **0.770** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
