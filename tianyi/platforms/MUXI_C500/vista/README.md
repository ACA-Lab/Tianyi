# Vista on MetaX C500

[Vista](https://github.com/OpenDriveLab/Vista) predicts future driving
frames from a single image. C500 and A100 use FP16 denoising, model
offload and 50 Euler EDM steps at 768 × 384 with guidance 2.5.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
[Vista checkpoint](https://huggingface.co/OpenDriveLab/Vista/blob/a92d28c7b3da931ec959d587153dc45fffe570ef/vista.safetensors) and
[OpenCLIP image encoder](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/blob/1c2b8495b28150b8a4922ee1c8edee224c284c0c/open_clip_pytorch_model.bin) from Hugging Face.

Example input · [road.jpg](../../../models/vista/road.jpg)

```sh
bash tianyi/platforms/MUXI_C500/vista/run.sh \
  --image /workspace/tianyi/models/vista/road.jpg --seed 42 --output-dir /outputs/vista
```

## Evaluation

The evaluator downloads frames from 15 fixed Virtual KITTI 2 sequences. It
supplies the first frame of each sequence and scores predictions for the
next 24 frames.
[Virtual KITTI 2 evaluation](../../../../evaluation/vkitti2_future/README.md)

```sh
python3 -m evaluation.vkitti2_future.evaluate_MUXIC500
```
