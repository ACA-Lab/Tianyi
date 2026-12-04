# HunyuanVideo 1.5 480p T2V

Tencent's sampler generates 49 frames at 848 × 480 and 24 fps with 50 steps, BF16, PyTorch attention and group CPU offload. Each request uses one A100. The launcher downloads the model and its text and vision components from Hugging Face and ModelScope. [Model and license](https://huggingface.co/tencent/HunyuanVideo-1.5/tree/9b49404b3f5df2a8f0b31df27a0c7ab872e7b038)

```sh
bash tianyi/models/hunyuan_video15_480p_t2v/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hunyuan_video15_480p_t2v/swimmer.mp4
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_video15_480p_t2v
```

The archived run scored **0.7674632440160413** across 16 VBench dimensions. All 15 clips decoded. This evaluation covers the 49-frame configuration. [Evaluation fixtures](../../../evaluation/vbench_t2v/README.md)
