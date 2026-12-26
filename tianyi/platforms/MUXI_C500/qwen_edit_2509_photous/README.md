# Qwen Edit 2509 Photous on MetaX C500

Photous is a LoRA for instruction-guided photo editing with Qwen Image Edit 2509. It takes the source image at its original size and generates a 1024 × 1024 edit. The launcher downloads the pinned base model and adapter from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Photous adapter](https://huggingface.co/joyfox/Qwen-Image-Edit-2509-photous/tree/7d0d3594e6ef74d1c4c65d26f9879dc85e081a87)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [portrait.jpg](../../../models/qwen_edit_2509_photous/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2509_photous/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_photous/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_photous --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_photous --phase generate
```

Share or copy `outputs/qwen_edit_2509_photous/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_photous --phase score --a100-judge
```

The accepted C500 run scored **0.776** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
