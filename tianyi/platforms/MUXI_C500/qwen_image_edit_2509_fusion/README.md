# Qwen-Image-Edit-2509-Fusion on MetaX C500

This workflow edits a source image using a text instruction. It uses the Qwen 2509 FP8 checkpoint with the Fusion and eight-step Lightning adapters. On C500, ComfyUI stores the UNet weights in FP8 and casts them to BF16 for inference. [Fusion adapter](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Fusion/tree/d93a7ff71904f71fe6d9f1a5784f6643b76f8e66) · [FP8 base](https://huggingface.co/aidiffuser/Qwen-Image-Edit-2509/tree/24b201bef83f0818a0470650c653541a9721dd41)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card. The launcher downloads the pinned weights from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_image_edit_2509_fusion/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_edit_2509_fusion/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2509_fusion/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2509_fusion --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2509_fusion --phase generate
```

Share or copy `outputs/qwen_image_edit_2509_fusion/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2509_fusion --phase score --a100-judge
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) scores 50 edited images against their sources and instructions. The accepted C500 score was **0.718**.
