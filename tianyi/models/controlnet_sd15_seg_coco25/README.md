# ControlNet 1.1 SD 1.5 Segmentation

M001176 runs Stable Diffusion 1.5 with a dedicated ControlNet, the EMA checkpoint and CLIP text encoder. The A100 run used FP16, UniPC, 20 steps, CFG 7 and seeds from the frozen COCO validation subset. [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_seg/tree/210682041b41097834006a910b8773f423343900)

UperNet ConvNeXt Small assigns ADE20K labels to the resized source photograph. The palette in the ControlNet model card turns the labels into a 512 × 512 conditioning image. For each generated image the evaluator computes class IoUs over the union of labels present in source and output. It averages classes within an image, then gives all 25 images equal weight. This measures agreement between pseudo-labels. [UperNet model](https://huggingface.co/openmmlab/upernet-convnext-small/tree/550b68d291f9a7e4874065c6eec0676b2ba821e6) [ControlNet palette](https://huggingface.co/lllyasviel/control_v11p_sd15_seg/blob/210682041b41097834006a910b8773f423343900/README.md)

Example input · [mug-regions.png](mug-regions.png)

```sh
bash tianyi/models/controlnet_sd15_seg_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_seg_coco25/mug-regions.png \
  --prompt 'A ceramic mug on a wooden table.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_seg_coco25
```

Archived COCO val25 UperNet同估计器语义分割mIoU（结构代理，越高越好） was **0.1193408110** over 25 images in `M001176-seg25-20261128`.
