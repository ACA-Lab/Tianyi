# Kairos 4B 480p Pretrained on MLU590

Kairos generates 640 × 480 video from text. Both platforms load the pretrained Kairos, Qwen2.5-VL AWQ and Wan2.1 VAE weights from pinned Hugging Face revisions. Each request runs the author's 50-step warmup and then a fresh 50-step generation, saving 81 frames at 16 fps. [Kairos checkpoint](https://huggingface.co/ACERobotics/kairos-sensenova-4B-480P-pretrained/tree/0afb530f52600f65b4184e75f5bb62fefb38f706)

## Inference

```sh
bash tianyi/platforms/MLU_590/kairos_pretrained_480p/run.sh --prompt 'A waterfall cascades down a high cliff' --seed 42 --output /outputs/kairos.mp4
```

## Evaluation

The evaluator generates 15 clips on MLU590 and scores them on the CPU. The archived mean over the 16 VBench dimensions was 0.590416 on MLU590 and 0.591414 on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model kairos_pretrained_480p
```
