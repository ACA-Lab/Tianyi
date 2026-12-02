# HunyuanVideo Diffusers

Generate 61 frames at 512 × 320 and 15 fps on one A100. The transformer runs in BF16 and the two text encoders and VAE in FP16. The pipeline uses tiled VAE decoding, model CPU offload and a CPU generator. Sampling takes 30 flow-matching steps with guidance 6. [Model release](https://huggingface.co/hunyuanvideo-community/HunyuanVideo/tree/e8c2aaa66fe3742a32c11a6766aecbf07c56e773)

```sh
bash tianyi/models/hunyuan_video_diffusers/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hunyuan_video_diffusers/sample.mp4
```

All 15 videos from `M000871-t2v-08` decoded successfully. The mean across the 16 VBench dimensions was **0.665729**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_video_diffusers
```
