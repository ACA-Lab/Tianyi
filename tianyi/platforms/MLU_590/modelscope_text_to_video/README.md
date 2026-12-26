# ModelScope Text-to-Video 1.7B on MLU590

ModelScope generates 200-frame clips from text prompts at 576 × 320 and 4 fps. It uses the published FP16 components, 25 DPM-Solver++ steps, guidance 8, VAE slicing and model CPU offload. MLU590 approximates the initial A100 noise from the same seed. [Checkpoint](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01)

## Inference

```sh
bash tianyi/platforms/MLU_590/modelscope_text_to_video/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/modelscope_text_to_video/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model modelscope_text_to_video
```

The archived 15-prompt VBench scores were 0.406773 on MLU590 and 0.405836 on A100.
