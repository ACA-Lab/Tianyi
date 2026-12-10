# StepVideo TI2V

Example input · [reference.jpg](reference.jpg)

```sh
GPU_ID=0,1,2,3 tianyi/models/stepvideo_ti2v/run.sh --image /workspace/tianyi/models/stepvideo_ti2v/reference.jpg --prompt "The subject turns toward the camera." --output /outputs/video.mp4
GPU_ID=0,1,2,3 python3 -m evaluation.vbench_i2v.evaluate --model stepvideo_ti2v --expected-frames 102
```

The reference image enters the native VAE conditioning path. The archived four-A100 BF16 run used 50 steps, guidance 9, time shift 13, and motion score 5. It generated 102 frames at 25 fps from a 992 × 544 request and exported a visible 960 × 540 frame. [Author code](https://github.com/stepfun-ai/Step-Video-TI2V/tree/27f252d14eece208fcf3d13b5faf3e048047046f) · [Published weights](https://huggingface.co/stepfun-ai/stepvideo-ti2v/tree/3d7471a88c57ddc1387b2eae46cd003dafbc8c5b)

The 15-pair test scored **0.8183304379431118** across ten VBench I2V dimensions. Its camera-motion examples all use the pan-left label. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
