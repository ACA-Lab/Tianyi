# SAM Segmentation ControlNet

Generate an image from a caption and a colored Segment Anything region map. The archived A100 run used SD 1.5 in FP32, 512 × 512 output, 30 PNDM steps, guidance 7.5 and ControlNet scale 1.0. [ControlNet](https://huggingface.co/mfidabel/controlnet-segment-anything/tree/22bf4d81a4c7557287815a53e1f55279836e2bfa) · [Segment Anything](https://github.com/facebookresearch/segment-anything)

Example input · [mug-regions.png](mug-regions.png)

```bash
bash tianyi/models/sam_segmentation_controlnet/run.sh --image /workspace/tianyi/models/sam_segmentation_controlnet/mug-regions.png \
    --prompt "A ceramic mug on a plain background" --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/coco_sam_segmentation/evaluate.py
```

The evaluation derives 100 conditions from COCO val2014 photographs and crop composites. SAM ViT-H produces region maps for both the references and generated images. Mean boundary F1 with a three-pixel square tolerance was **0.75187319**. [COCO](https://cocodataset.org/#download)
