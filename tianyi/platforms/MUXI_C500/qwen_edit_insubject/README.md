# Qwen Image Edit InSubject on MetaX C500

InSubject applies a text instruction to a reference image using a LoRA on the original Qwen Image Edit checkpoint. It crops and resizes the source to 512 × 512 with Lanczos and generates the edit in 50 steps. The launcher downloads the pinned base model and adapter. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [InSubject adapter](https://huggingface.co/peteromallet/Qwen-Image-Edit-InSubject/tree/3d5f8a91cc7b0eaf8eee3648afd58e683b53d117)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_edit_insubject/run.sh \
  --image /assets/input.jpg --prompt "Change the jacket to dark green" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_insubject
```

The accepted C500 run scored **0.790** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
