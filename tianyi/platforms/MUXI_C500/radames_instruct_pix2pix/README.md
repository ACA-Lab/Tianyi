# Radames InstructPix2Pix on MetaX C500

InstructPix2Pix edits a source image using a text instruction. The C500 launcher downloads the same FP16 checkpoint used on A100 and keeps the input resolution for inference. [Model weights](https://huggingface.co/radames/instruct-pix2pix-img2img/tree/d984c358e5297da5385b7b807d2af7bf7f86aed4)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/radames_instruct_pix2pix/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/radames_instruct_pix2pix/run.sh \
  --image /workspace/tianyi/models/radames_instruct_pix2pix/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model radames_instruct_pix2pix
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) applies one instruction per image and scores 50 edits. The accepted C500 score was **0.510**.
