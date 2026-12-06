# Kairos Robot 4B 480p Distilled on MLU590

Kairos generates video from text using a 4B distilled transformer. The shared image fetches the pinned Kairos checkpoint, Qwen2.5-VL AWQ text encoder and Wan2.1 VAE from Hugging Face. [Model and license](https://huggingface.co/ACERobotics/kairos-sensenova-robot-4B-480P-distilled/tree/2bd664a08c1db64a9c38eea38f6d6ab58b379b5f)

## Inference

One MLU590 runs BF16 denoising with MLU FlashAttention and four DMD steps. The position encoding keeps the original Float64 arithmetic on CPU. Tiled VAE decoding produces 81 frames at 640 × 480 and 16 fps.

```sh
bash tianyi/platforms/MLU_590/kairos_robot_distilled_480p/run.sh \
  --prompt 'A robot arm picks up a small red block' --seed 42 \
  --output /outputs/kairos_robot_distilled_480p/robot.mp4
```

## Evaluation

VBench generates 15 clips and averages 16 dimensions on MLU590. Motion smoothness uses the AMT warp with clamped coordinates at frame boundaries. The archived mean was **0.652093**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model kairos_robot_distilled_480p
```
