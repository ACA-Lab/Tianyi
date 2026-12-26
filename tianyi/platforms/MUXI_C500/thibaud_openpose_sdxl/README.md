# Thibaud SDXL OpenPose on MetaX C500

This ControlNet generates a 1024 × 1024 SDXL image from a pose map and a text prompt. It uses FP16, 25 denoising steps, guidance 5 and ControlNet strength 1. The launcher downloads the ControlNet and SDXL base weights. [OpenPose ControlNet][weights] · [SDXL base][sdxl]

Build the [shared C500 image][image], set `MUXI_RENDER_DEVICE` and place the pose map under `outputs`.

~~~sh
tianyi/platforms/MUXI_C500/thibaud_openpose_sdxl/run.sh \
  --image /outputs/pose.png --prompt 'full-body photo of one person' \
  --seed 42 --output /outputs/person.png
~~~

The [COCO OpenPose evaluation][evaluation] renders 100 pose maps from the validation annotations and scores the generated people against the annotated joints.

~~~sh
python3 -m evaluation.coco_openpose.evaluate_MUXIC500 --model thibaud_openpose_sdxl
~~~

[weights]: https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0/tree/1db673ed3dad75181fcf2e24f827597fe34e97b7
[sdxl]: https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/coco_openpose/README.md
