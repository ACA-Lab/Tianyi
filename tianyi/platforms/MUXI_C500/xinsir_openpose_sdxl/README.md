# Xinsir OpenPose ControlNet SDXL on MetaX C500

[Xinsir OpenPose ControlNet](https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0)
guides [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
with a pose map. The caption describes the scene, and the map places the
people in it. This [A100 pipeline](../../../models/xinsir_openpose_sdxl/README.md)
uses red joints and green limbs on a black background.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card. Put a pose map in the input directory. The first run
downloads the weights from Hugging Face.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/xinsir_openpose_sdxl/run.sh \
  --image /assets/pose.png --prompt 'A cyclist riding along a path' \
  --seed 42 --output /outputs/cyclist.png
```

Both platforms generate 768 × 576 images in 20 DPM-Solver multistep
iterations with guidance 7.5 and control strength 1.

## Evaluation

The [COCO benchmark](../../../../evaluation/coco_person_control/README.md)
draws pose maps from the annotated keypoints and scores 100 generated images
against their captions.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model xinsir_openpose_sdxl
```
