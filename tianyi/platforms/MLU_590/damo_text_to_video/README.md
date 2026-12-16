# DAMO Text-to-Video 1.7B on MLU590

The [DAMO checkpoint](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01) generates 200 frames at 576 × 320 from one prompt. Playback at 4 fps gives a 50-second clip. Both platforms use FP16, 25 DPM-Solver++ steps and guidance 8. The VAE decodes one frame at a time to limit device memory use.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The runner uses them to generate the initial noise from the seed and downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/damo_text_to_video/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/damo_text_to_video/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model damo_text_to_video
```

VBench scores 15 clips across 16 dimensions. Its networks run on MLU590 and the AMT optical flow warp runs on CPU. The recorded means were 0.406320 on MLU590 and 0.405790 on A100.
