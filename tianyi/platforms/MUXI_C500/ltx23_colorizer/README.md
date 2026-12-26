# LTX-2.3 IC-LoRA Colorizer on MetaX C500

The LTX-2.3 Colorizer adds color to grayscale video while preserving the scene and motion. It takes a grayscale MP4 with an audio track and its first frame as a PNG. Add a silent track for footage without audio. The C500 launcher uses the same workflow and Hugging Face checkpoints as A100. [Colorizer weights][weights]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [avatar-gray-motion.mp4](../../../models/ltx23_colorizer/avatar-gray-motion.mp4) · [avatar.png](../../../models/ltx23_colorizer/avatar.png)

~~~sh
tianyi/platforms/MUXI_C500/ltx23_colorizer/run.sh \
  --video /workspace/tianyi/models/ltx23_colorizer/avatar-gray-motion.mp4 \
  --first-frame /workspace/tianyi/models/ltx23_colorizer/avatar.png --seed 42 \
  --output /outputs/colorized.mp4
~~~

The [DAVIS evaluation][evaluation] generates 100 grayscale clips of 17 frames each and computes RGB PSNR, SSIM and temporal color consistency on the resulting clips.

~~~sh
python3 -m evaluation.davis_colorizer.evaluate_MUXIC500
~~~

[weights]: https://huggingface.co/DoctorDiffusion/LTX-2.3-IC-LoRA-Colorizer/tree/2358e0e09a2205c6fda7f6e087757f0347d7f0ad
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/davis_colorizer/README.md
