# SANA-Video 2B 480p on MLU590

SANA-Video 2B turns a text prompt into a video. This entry runs the NVlabs release with its original checkpoint, Gemma text encoder and Wan VAE. It uses 50 flow DPM-Solver steps and writes 81 frames at 832 × 480 and 16 fps. The model downloads its weights from pinned Hugging Face revisions. [Model weights](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p/tree/7dd4f2fcddc7db57597238d728e1f430129827ff)

## Inference

```sh
bash tianyi/platforms/MLU_590/sana_video_2b_480p_native/run.sh --prompt 'A sailboat crosses a quiet lake' --seed 42 --output /outputs/sana-video.mp4
```

## Evaluation

The shared VBench evaluator generates 15 clips on MLU590 and scores them on the CPU. The archived 16-dimension mean was 0.766226 on MLU590 and 0.759864 on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sana_video_2b_480p_native
```
