# ModelScope Text-to-Video 1.7B

Generate 200 frames at 576 × 320 and 4 fps on one A100. The FP16 pipeline uses a CUDA generator, 25 DPM-Solver steps and guidance 8. The long-video setup enables model CPU offload and VAE slicing. The encoder receives the floating-point RGB frames produced by Diffusers. [Model release](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01)

```sh
bash tianyi/models/modelscope_text_to_video/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/modelscope_text_to_video/sample.mp4
```

All 15 videos from `M000075-t2v-14` decoded successfully. The mean across the 16 VBench dimensions was **0.405836**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model modelscope_text_to_video
```
