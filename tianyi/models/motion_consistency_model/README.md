# Motion Consistency Model

This route merges the ModelScope LAION adapter into the FP16 ModelScope 1.7B pipeline. On one A100, the LCM scheduler uses four steps, guidance 1.0 and timestep scaling 4.0. It generates 16 frames at 256 × 256 and encodes them at 7 fps. [Adapter](https://huggingface.co/yhzhai/mcm/tree/bdd0be7b07c5e6a1e0b8ca3995ea5de2691fd1d6) · [Base model and non-commercial license](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01)

```sh
bash tianyi/models/motion_consistency_model/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/motion_consistency_model/swimmer.mp4
python3 evaluation/vbench_t2v/evaluate.py --model motion_consistency_model
```

All 15 archived clips decoded. Their mean across the 16 VBench dimensions was **0.678529**. [Evaluation fixtures and scoring](../../../evaluation/vbench_t2v/README.md)
