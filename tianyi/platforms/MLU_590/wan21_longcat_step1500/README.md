# Wan2.1 LongCat step 1500 on MLU590

[LongCat step 1500](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1500/tree/791dc13f1e672d4643c736b273d8c91a85da6b40) is a text-to-video LoRA for [Wan2.1 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b). The loader applies the adapter at scale 1 and runs the model in BF16.

## Inference

Generate 81 frames at 832 × 480 with 50 UniPC steps and guidance 4.5. The output is an H.264 video at 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan21_longcat_step1500/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_longcat_step1500/sample.mp4
```

## VBench

The evaluator generates 15 clips with CPU seeds 42–56 and reports the mean over 16 dimensions. Scoring runs on CPU.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_longcat_step1500
```
