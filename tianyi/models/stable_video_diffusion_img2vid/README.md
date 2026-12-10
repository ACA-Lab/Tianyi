# Stable Video Diffusion Img2Vid

Animate one image on an A100 with the FP16 checkpoint, model CPU offload and a CPU generator. The pipeline receives the original RGB image and performs its own preprocessing. The archived run used 20 Euler steps, motion bucket 127 and noise augmentation 0.02. It produced 14 frames at 1024 × 576 and 7 fps, decoding 2 frames at a time. All nine files in the linked release match the archived checkpoint. [Model release](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid/tree/9cf024d5bfa8f56622af86c884f26a52f6676f2e)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/stable_video_diffusion_img2vid/run.sh --image /workspace/tianyi/models/stable_video_diffusion_img2vid/bear.jpg --seed 42 --output /outputs/stable_video_diffusion_img2vid/bear.mp4
```

VBench uses the 15 fixture descriptions for scoring. Generation is conditioned only on the corresponding images. All 15 videos in `M001930-i2v-07` decoded successfully. Their ten-dimension mean was **0.78269**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model stable_video_diffusion_img2vid
```
