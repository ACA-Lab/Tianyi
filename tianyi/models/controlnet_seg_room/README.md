# Room Segmentation ControlNet

[Room Segmentation ControlNet](https://huggingface.co/BertChristiaens/controlnet-seg-room) uses UperNet to turn the source image into an ADE20K color map for the [author's inpainting pipeline](https://huggingface.co/spaces/controlnet-interior-design/controlnet-seg/tree/ba749e75940f6f90a123e8b0824fbd1fd2ab1379). The runner uses the author's default all-region mask, 50 UniPC steps and one A100 in FP16. All three checkpoints download from their pinned Hugging Face revisions.

Example input · [room.jpg](room.jpg)

```bash
bash tianyi/models/controlnet_seg_room/run.sh \
    --image /workspace/tianyi/models/controlnet_seg_room/room.jpg --prompt "A kitchen with blue walls" \
    --seed 42 --output outputs/controlnet_seg_room/room.png
```

The archived [ImgEdit50](../../../evaluation/imgedit/README.md) run scored **0.502** (2.51 out of 5).

```bash
python3 evaluation/imgedit/evaluate.py --model controlnet_seg_room
```
