# ModelScope Text-to-Video 1.7B Legacy

Generate 16 frames at 576 × 320 and 4 fps on one A100. The legacy FP16 pipeline replaces its DDIM scheduler with DPM-Solver, enables model CPU offload and runs 25 steps with guidance 8. It uses a CUDA generator and truncates the normalized RGB samples to eight bits before encoding. [Model release](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b-legacy/tree/573576b33767ea22976fb6f62fed00905046d06e)

```sh
bash tianyi/models/modelscope_text_to_video_legacy/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/modelscope_text_to_video_legacy/sample.mp4
```

All 15 videos from `M000076-t2v-24` decoded successfully. The mean across the 16 VBench dimensions was **0.651203**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model modelscope_text_to_video_legacy
```
