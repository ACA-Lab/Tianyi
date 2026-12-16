# ModelScope Text-to-Video 1.7B Legacy on MLU590

The [legacy checkpoint](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b-legacy/tree/573576b33767ea22976fb6f62fed00905046d06e) turns a prompt into a four-second clip at 576 × 320 and 4 fps. Both platforms use FP16, 25 DPM-Solver++ steps and guidance 8. The text encoder, UNet and VAE run on the MLU in turn. Idle components stay in host memory.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/modelscope_text_to_video_legacy/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/modelscope_text_to_video_legacy/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model modelscope_text_to_video_legacy
```

The evaluator generates 15 clips with seeds 42 through 56 and scores 16 VBench dimensions on CPU. The recorded means were 0.655281 on MLU590 and 0.651203 on A100.
