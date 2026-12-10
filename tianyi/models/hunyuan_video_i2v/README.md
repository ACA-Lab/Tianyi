# HunyuanVideo-I2V

The 720p image-to-video sampler uses LLaVA-Llama-3 8B and CLIP ViT-L/14. It runs 50 reverse-flow steps with shift 7, embedded guidance 6, stability mode and CPU offload. [Tencent weights](https://huggingface.co/tencent/HunyuanVideo-I2V/tree/3914f209367854b5e470f062c33159d5ab139e1e) · [Author sampler](https://github.com/Tencent-Hunyuan/HunyuanVideo-I2V/tree/c8bba70b9517f08d770a9a2a3d1e93cc6d5b7949)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/hunyuan_video_i2v/run.sh --image /workspace/tianyi/models/hunyuan_video_i2v/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/hunyuan_video_i2v/sample.mp4
```

Run `M002024-i2v-06` used one A100 with seeds 42–56. All 15 VBench-I2V samples decoded at 960 × 960, 33 frames and 24 fps. The mean across the 10 dimensions was **0.7531778955140513**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model hunyuan_video_i2v
```
