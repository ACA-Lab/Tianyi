# Room Segmentation ControlNet on MLU590

[Room Segmentation ControlNet](https://huggingface.co/BertChristiaens/controlnet-seg-room/tree/eec5f17a97c1f266172d3ab531d675fbe6682ce9)
uses a segmentation map to preserve the layout of a room while changing
its appearance. The [author's default mask](https://huggingface.co/spaces/controlnet-interior-design/controlnet-seg/tree/ba749e75940f6f90a123e8b0824fbd1fd2ab1379)
selects all regions.

## Inference

The runner downloads ControlNet, SD 1.5 Inpainting and UperNet from the
[pinned Hugging Face revisions](../../../models/controlnet_seg_room/config.json).

Example input · [room.jpg](../../../models/controlnet_seg_room/room.jpg)

```bash
bash tianyi/platforms/MLU_590/controlnet_seg_room/run.sh \
  --image /workspace/tianyi/models/controlnet_seg_room/room.jpg \
  --prompt 'A kitchen with blue walls' \
  --seed 42 --output /outputs/controlnet_seg_room/blue.png
```

UperNet builds the 512 × 512 map on CPU. The FP16 diffusion pipeline
runs on MLU590 with 50 UniPC steps and guidance 7. The CPU solves
UniPC's 2 × 2 systems for the scheduler coefficients.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model controlnet_seg_room
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50
edits with seeds 42–91. The mean was **2.50/5 (0.500)** on MLU590 and
**2.51/5 (0.502)** on A100.
