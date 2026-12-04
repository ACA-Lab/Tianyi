# LongCat-Video

The archived run used two A100s with context parallelism and BF16 weights. It generated 93 frames at 832 × 480 and 15 fps with 50 flow-matching steps and CFG 4. The prompt encoder runs on rank 0 and moves to CPU after encoding. [Author source](https://github.com/meituan-longcat/LongCat-Video/tree/6b3f4b8582a8bc3f20f795735f5383716c4ba794) · [Checkpoint](https://huggingface.co/meituan-longcat/LongCat-Video/tree/03b55529b1d1d4045f5fbe14d65c8c6e8116b278)

```bash
GPU_ID=0,1 bash tianyi/models/longcat_video/run.sh --prompt 'a person swimming in ocean'
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model longcat_video
```

The archived VBench score is **0.707948**, the macro mean of 16 dimensions on the frozen 15-prompt subset.
