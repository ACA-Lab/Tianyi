# Stable Video Diffusion XT 1.1 TensorRT

The launcher downloads the optimized UNet ONNX from Hugging Face and the framework components from ModelScope. The first run builds and caches a TensorRT 8.6.1 engine. That build took about 55 minutes on the archived A100. [ONNX weights](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1-tensorrt/tree/32eaa3e7d521d402740f134d3390c9697fb99f3e) · [Framework weights](https://modelscope.cn/models/stabilityai/stable-video-diffusion-img2vid-xt-1-1) · [TensorRT demo](https://github.com/rajeevsrao/TensorRT/tree/2fbf0a441dab256b7c2847ca04ec02f9296cf644/demo/Diffusion)

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/stable_video_diffusion_xt_tensorrt/run.sh --image /workspace/tianyi/models/stable_video_diffusion_xt_tensorrt/bench.jpg --output /outputs/svd.mp4
python3 -m evaluation.vbench_i2v.evaluate --model stable_video_diffusion_xt_tensorrt
```

The archived run scored **0.774963** over 15 VBench I2V pairs. It used 25 Euler steps at 640 × 384, with 25 output frames at 10 fps. The model uses frame-rate conditioning of 7 and takes only the condition image as input. [VBench I2V](../../../evaluation/vbench_i2v/README.md)
