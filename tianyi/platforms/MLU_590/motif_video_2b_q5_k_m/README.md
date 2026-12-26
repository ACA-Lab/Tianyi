# Motif-Video 2B Q5_K_M on MLU590

This text-to-video model uses a [Q5_K_M transformer](https://huggingface.co/Motif-Technologies/Motif-Video-2B-GGUF/tree/799559ab40833164e12a3f4c2b283d34765a082e) with the [Motif-Video 2B](https://huggingface.co/Motif-Technologies/Motif-Video-2B/tree/6748a1f5861a859aca13b30a0c65dd6f9942ca35) text encoder and VAE. It generates 121 frames at 1280 × 736 and 24 fps in 50 FlowMatch Euler steps.

## Inference

Run from the repository root. The first run downloads both snapshots from Hugging Face. The pipeline moves each component to the MLU when needed and uses BF16 compute. Rotary frequencies and the guidance projection use FP32 on MLU.

```sh
bash tianyi/platforms/MLU_590/motif_video_2b_q5_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model motif_video_2b_q5_k_m
```

Both platforms use the same [sampling settings](../../../models/motif_video_2b_q5_k_m/config.json) and Diffusers video export. The evaluator generates 15 clips with seeds 42–56 and averages the 16 VBench dimension scores. The MLU590 run scored **0.575416**.
