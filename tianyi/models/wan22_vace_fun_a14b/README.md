# Wan2.2-VACE-Fun-A14B

This text-to-video route uses the release’s high- and low-noise VACE transformers with a zero-valued source video and a mask covering every frame. On one A100 it generates 81 frames at 832 × 480 and 16 fps. Both experts use BF16 and sequential CPU offload. The archived run used 50 flow-matching steps, guidance scale 5, shift 12, expert boundary 0.875 and TeaCache. [Model release](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B/tree/4438caabbfdd7437bbb0283d86cb200d1b7223ba) · [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

```sh
bash tianyi/models/wan22_vace_fun_a14b/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/sample.mp4
```

All 15 archived outputs decoded. The mean over the 16 official VBench dimensions was **0.661911**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_vace_fun_a14b
```
