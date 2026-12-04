# HunyuanVideo FP8

The A100 run used two GPUs with Ulysses sequence parallelism. The native FP8 sampler ran 50 steps at 1280 × 720 and saved 17 frames at 24 fps. Set GPU_ID to two GPU indices to select different devices. [Author code and license](https://github.com/Tencent-Hunyuan/HunyuanVideo/tree/e748c73ac064728bf6bd15b1cdb8161e55a4f331) · [Weights and settings](config.json)

~~~bash
bash tianyi/models/hunyuan_video_fp8/run.sh --prompt 'A train crosses a bridge' \
    --output /outputs/generated.mp4
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_video_fp8
~~~

The archived 15-prompt VBench score is **0.584627656156532**, the mean of 16 dimensions. This 17-frame proxy uses one clip per prompt. The full B1 protocol calls for longer clips and additional videos.
