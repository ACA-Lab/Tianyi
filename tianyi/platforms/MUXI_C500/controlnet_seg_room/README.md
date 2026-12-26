# Room Segmentation ControlNet on MetaX C500

This model redecorates a room while following its semantic layout. UperNet labels the 512 × 512 source image on CPU. The FP16 inpainting pipeline uses these labels and a full white mask to edit every region. On C500 it runs 50 UniPC steps with PyTorch attention, guidance 7 and ControlNet strength 1.

## Inference

[Build the shared image](../README.md#setup) from the repository root. Set your card's render node.

Example input · [room.jpg](../../../models/controlnet_seg_room/room.jpg)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_seg_room/run.sh \
  --image /workspace/tianyi/models/controlnet_seg_room/room.jpg \
  --prompt 'A kitchen with blue walls' \
  --seed 42 --output /outputs/edited.png
```

The [author's pipeline](https://huggingface.co/spaces/controlnet-interior-design/controlnet-seg) uses [Room ControlNet](https://huggingface.co/BertChristiaens/controlnet-seg-room), [Stable Diffusion Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) and [UperNet](https://huggingface.co/openmmlab/upernet-convnext-small). The first run downloads the weights.

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_seg_room
```

The [50-image ImgEdit evaluation](../../../../evaluation/imgedit/README.md) scored **0.494** on C500 and **0.502** on A100.
