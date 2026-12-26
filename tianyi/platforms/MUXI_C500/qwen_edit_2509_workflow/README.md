# Qwen Edit 2509 Workflow on MetaX C500

This ComfyUI workflow edits a source image from a text instruction. It uses
the BF16 Qwen Edit 2509 base, the dx8152 DiffSynth ControlNet, and the
Lightning V1.1 adapter. Both platforms apply a full-frame mask and use
eight Euler steps at guidance 1.0.
[ControlNet weights](https://huggingface.co/dx8152/Qwen-Edit-2509-workflow/tree/fde42efefb0e283ffa7ecbd09fe7d24a4c2ef6ce) ·
[Qwen Edit 2509 base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) ·
[Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.
The first run downloads the three checkpoints from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_edit_2509_workflow/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2509_workflow/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_workflow/castle.jpg \
  --prompt 'Render this scene as a watercolor.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_workflow
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) scores 50
edits against their source images and instructions. The archived C500 outputs
scored **0.782** with the same Judge configuration as the A100 run, which scored
**0.802**.
