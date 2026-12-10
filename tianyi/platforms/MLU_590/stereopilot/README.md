# StereoPilot on MLU590

[StereoPilot](https://github.com/KlingAIResearch/StereoPilot) generates the
right view of a stereo pair from a monocular video. Its Wan transformer runs
one forward pass per clip. The default domain is parallel stereo.

Build the shared image. Place an 81-frame, 16 fps clip and its one-line prompt
in `outputs/left.mp4` and `outputs/left.txt`. The runner downloads the pinned
StereoPilot and Wan2.1 weights from Hugging Face.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/stereopilot/run.sh \
  --video /outputs/left.mp4 --output-dir /outputs/stereopilot
```

```bash
python3 evaluation/stereopilot_vkitti2/evaluate_MLU590.py --model stereopilot
```

The evaluation downloads the required RGB frames from Virtual KITTI 2 and
uses 15 left/right camera clips from Scene01. It reports the mean Mono2Stereo
SIoU across the clips. See [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)
for the dataset and its terms.
