# SAM Segmentation ControlNet on MetaX C500

This ControlNet uses a colored Segment Anything region map to guide Stable Diffusion 1.5. It generates 512 × 512 images in FP32 with 30 PNDM steps, guidance 7.5 and ControlNet scale 1.0. [ControlNet weights](https://huggingface.co/mfidabel/controlnet-segment-anything/tree/22bf4d81a4c7557287815a53e1f55279836e2bfa)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the Stable Diffusion base and ControlNet weights from Hugging Face.

Example input · [mug-regions.png](../../../models/sam_segmentation_controlnet/mug-regions.png)

~~~sh
tianyi/platforms/MUXI_C500/sam_segmentation_controlnet/run.sh \
  --image /workspace/tianyi/models/sam_segmentation_controlnet/mug-regions.png \
  --prompt 'A ceramic mug on a plain background' \
  --seed 42 --output /outputs/bench.png
~~~

The [COCO SAM evaluation](../../../../evaluation/coco_sam_segmentation/README.md) prepares region maps from 100 COCO references and reports mean boundary F1 with a three-pixel tolerance.

~~~sh
python3 -m evaluation.coco_sam_segmentation.evaluate_MUXIC500
~~~
