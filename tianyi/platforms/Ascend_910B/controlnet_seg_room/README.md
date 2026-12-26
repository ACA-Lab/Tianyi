# Room Segmentation ControlNet on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [ControlNet](https://huggingface.co/BertChristiaens/controlnet-seg-room), SD Inpainting and UperNet from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/controlnet_seg_room/run.sh --image /outputs/input.jpg --prompt 'Redesign the room in Scandinavian style.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model controlnet_seg_room
```
