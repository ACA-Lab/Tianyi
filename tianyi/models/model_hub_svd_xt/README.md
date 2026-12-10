# Model Hub Stable Video Diffusion XT

Animate one image on an A100 with the FP16 checkpoint, model CPU offload and a CPU generator. The pipeline receives the original RGB image and performs its own preprocessing. The archived run used 25 Euler steps, motion bucket 127 and noise augmentation 0.02. It produced 25 frames at 1024 × 576 and 7 fps, decoding 2 frames at a time. [Model release](https://huggingface.co/model-hub/stable-video-diffusion-img2vid-xt/tree/1d895bc95aff6e2cf61019a61e1f9ad7964f1889)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/model_hub_svd_xt/run.sh --image /workspace/tianyi/models/model_hub_svd_xt/bear.jpg --seed 42 --output /outputs/model_hub_svd_xt/bear.mp4
```

VBench uses the 15 fixture descriptions for scoring. Generation is conditioned only on the corresponding images. All 15 videos in `M001294-i2v-07` decoded successfully. Their ten-dimension mean was **0.8238522814223348**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model model_hub_svd_xt
```
