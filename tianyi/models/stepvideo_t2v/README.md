# StepVideo T2V

```sh
GPU_ID=0,1,2,3 tianyi/models/stepvideo_t2v/run.sh --prompt "A red kite travels above a green field." --output /outputs/kite.mp4
GPU_ID=0,1,2,3 python3 -m evaluation.vbench_t2v.evaluate --model stepvideo_t2v
```

The native runner uses four A100 GPUs with tensor parallelism. The archived BF16 run generated 34 frames at 25 fps, requested a 992 × 544 canvas, and used the author export crop to 960 × 540. Sampling used 50 steps, guidance 9, and time shift 13. [Author code](https://github.com/stepfun-ai/Step-Video-T2V/tree/675e08c0dd08aaf60b4da1a2ce57e9bd0d8af31c) · [Published weights](https://huggingface.co/stepfun-ai/stepvideo-t2v/tree/7a2b639ca2685350e87a4df7e4026285309f7fb6)

The 15-prompt run scored **0.6845655945185676** on the equal-weight 16-dimension VBench proxy. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
