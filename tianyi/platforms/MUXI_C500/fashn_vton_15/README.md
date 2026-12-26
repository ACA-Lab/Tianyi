# FASHN VTON 1.5 on MetaX C500

FASHN VTON dresses a person in a garment from a flat-lay reference. Both platforms use 30 steps, guidance 1.5 and the same seeds for the top-garment protocol. C500 loads the checkpoint on CPU before moving the try-on model to the accelerator in BF16. DWPose runs on CPU. The first run downloads the pinned [try-on weights](https://huggingface.co/fashn-ai/fashn-vton-1.5/tree/7720683168567eb5a2a4c67f15116c6e29c83ded), [DWPose weights](https://huggingface.co/fashn-ai/DWPose/tree/548b5df25b84d9f4aac0611dfa1c2a7a12f15571) and [human parser weights](https://huggingface.co/fashn-ai/fashn-human-parser/tree/1f80c34dbab321c5730dda5c3fea279fd3e97498).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [avatar-person.jpg](../../../models/fashn_vton_15/avatar-person.jpg) · [example-shirt.png](../../../models/fashn_vton_15/example-shirt.png)

```sh
bash tianyi/platforms/MUXI_C500/fashn_vton_15/run.sh \
  --image /workspace/tianyi/models/fashn_vton_15/avatar-person.jpg \
          /workspace/tianyi/models/fashn_vton_15/example-shirt.png \
  --seed 42 --output /outputs/tryon.png
```

## Evaluation

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model fashn_vton_15
```

The original Judge scored the 50 C500 outputs **0.844**, against **0.838** on A100. [VITON-HD evaluation and data terms](../../../../evaluation/viton_hd_edit/README.md)
