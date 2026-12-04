# SHINE SHUTTLE V1

SHINE SHUTTLE adds a motion LoRA at scale 0.5 to the author's EpicRealism base and AnimateDiff v1.5.3 adapter. The A100 run used FP32 with CPU offload, 30 DDIM steps and guidance 7.5. It generated 49 frames at 848 × 480 and 16 fps. The longer clip uses the original 32 sinusoidal positions followed by 17 more positions from the same formula. [Motion LoRA](https://huggingface.co/DREX-Institute/SHINE_SHUTTLE-V1) · [EpicRealism weights](https://huggingface.co/porupo/EpicRealism)

```sh
bash tianyi/models/shine_shuttle_v1/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/shine_shuttle_v1/swimmer.mp4
python3 evaluation/vbench_t2v/evaluate.py --model shine_shuttle_v1
```

The archived run distributed 15 independent single-GPU requests across A100s. All clips decoded, and their 16-dimension VBench mean was **0.38072812191390626**. [Evaluation fixtures and scoring](../../../evaluation/vbench_t2v/README.md)
