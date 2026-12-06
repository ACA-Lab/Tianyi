# Qwen Edit General Remover on MetaX C500

General Remover uses a Qwen Image Edit adapter to remove objects described in a text instruction. The launcher resizes the input to 512 × 512 and generates the edit in 50 steps. It downloads the pinned base model and adapter from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [Remover adapter](https://huggingface.co/starsfriday/Qwen-Image-Edit-Remover-General-LoRA/tree/56f3e54794cfd0181ad18e40fe144cebff014708)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_edit_general_remover/run.sh \
  --image /assets/input.jpg --prompt "Remove the trash can by the door" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_general_remover
```

The accepted C500 run scored **0.636** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
