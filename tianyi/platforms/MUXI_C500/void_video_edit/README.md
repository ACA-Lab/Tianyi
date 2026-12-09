# Netflix VOID on MetaX C500

VOID removes objects and their interactions from video. The input directory contains `input_video.mp4`, the four-class mask `quadmask_0.mp4`, and `prompt.json` with a `bg` field describing the desired background. The first pass uses BF16, 30 DDIM steps, model CPU offload and the author's 85-frame window at 12 fps. It downloads the [VOID checkpoint][weights] and [CogVideoX-Fun base][base] from Hugging Face.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Place the input directory under the repository's `outputs` directory.

~~~sh
tianyi/platforms/MUXI_C500/void_video_edit/run.sh \
  --input-dir /outputs/void/input --output-dir /outputs/void/result --seed 42
~~~

The [lime example evaluation][evaluation] scores the background pixels on the 46 source frames before video encoding.

~~~sh
python3 -m evaluation.void_lime.evaluate_MUXIC500
~~~

[weights]: https://huggingface.co/netflix/void-model/tree/1a0ed95d55ff6a85b7501ce82cde21d3be695943
[base]: https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP/tree/85e5c23b6e864261d86dd9f26cd1cd96621d811e
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/void_lime/README.md
