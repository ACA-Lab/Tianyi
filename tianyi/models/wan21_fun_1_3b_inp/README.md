# Wan2.1-Fun-1.3B-InP

Use the native text-to-video route to generate 81 frames at 832 × 480 and 16 fps on one A100. The author’s empty image and mask helper prepares the unconditional video input. [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP/tree/9bcbbcf673c0e6a996df6f3f25bee596ffa36d47) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The recorded run used BF16, 50 flow-matching steps, guidance scale 6, TeaCache and full-model CUDA placement. [Inference settings](config.json)

```sh
bash tianyi/models/wan21_fun_1_3b_inp/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/wan21_fun_1_3b_inp/sample.mp4
```

All 15 archived videos decoded successfully. The mean over the 16 official VBench dimensions was **0.642614**. Run the full evaluation from the repository root. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_1_3b_inp
```
