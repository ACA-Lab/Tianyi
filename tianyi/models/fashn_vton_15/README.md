# FASHN VTON 1.5

The native try-on pipeline receives a person image and a flat-lay top. Its API takes the garment category and photo type directly. The Judge receives the frozen text instruction. The scored run enabled segmentation-free generation, sampled one result in 30 steps with guidance 1.5 and passed fixture seeds 42–91 to the author’s PyTorch, CUDA and NumPy seed setup. VITON-HD’s 768 × 1024 inputs produced 576 × 768 images. [FASHN code](https://github.com/fashn-AI/fashn-vton-1.5/tree/7c0f10af3f91ad4048fe9729c470a13ef905d25a) · [Try-on weights](https://huggingface.co/fashn-ai/fashn-vton-1.5/tree/7720683168567eb5a2a4c67f15116c6e29c83ded) · [DWPose](https://huggingface.co/fashn-ai/DWPose/tree/548b5df25b84d9f4aac0611dfa1c2a7a12f15571)

Example inputs · [avatar-person.jpg](avatar-person.jpg) · [example-shirt.png](example-shirt.png)

```sh
bash tianyi/models/fashn_vton_15/run.sh \
  --image /workspace/tianyi/models/fashn_vton_15/avatar-person.jpg \
          /workspace/tianyi/models/fashn_vton_15/example-shirt.png \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.viton_hd_edit.evaluate --model fashn_vton_15
```

Run `M000644-edit-01` scored all 50 VITON-HD pairs on one A100-SXM4-40GB. The mean was **4.19/5 (0.838)**, with zero dimension-order violations. The human parser’s SegFormer license restricts use to non-commercial research or evaluation. [VITON-HD data and terms](../../../evaluation/viton_hd_edit/README.md) · [FASHN Human Parser weights](https://huggingface.co/fashn-ai/fashn-human-parser/tree/1f80c34dbab321c5730dda5c3fea279fd3e97498) · [NVIDIA SegFormer license](https://github.com/NVlabs/SegFormer/blob/1022b45ddb0d18c6288683d60139ac9b1e83a5f2/LICENSE)
