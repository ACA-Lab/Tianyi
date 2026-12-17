# Open-Sora v2 on MLU590

[Open-Sora v2](https://github.com/hpcaitech/Open-Sora/tree/7ad6a96a135feb81f755c84fb391818718f6beb2) first generates a 1024 × 576 image with FLUX. Open-Sora uses it as the first frame of a 129-frame video at 336 × 192 and 24 fps.

## Inference

The [A100 entry](../../../models/opensora_v2/infer.py) downloads the [checkpoints](https://huggingface.co/hpcai-tech/Open-Sora-v2/tree/5dd4b85059c49be387828d833060d80036cb160d) and runs both stages with the same seed. T5 stays on the CPU. The MLU runs FLUX and Open-Sora in turn, using BF16 and FlashAttention 2.

```sh
bash tianyi/platforms/MLU_590/opensora_v2/run.sh --prompt "Rain falling gently on the ocean" --seed 42 --output /outputs/opensora-v2.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model opensora_v2
```

[VBench](../../../../evaluation/vbench_t2v) runs 15 prompts with seeds 42–56. Each stage uses 50 steps. The video stage uses text guidance 7.5 and image guidance 3.0. The clips and 16 scores are saved in `outputs/opensora_v2/vbench-t2v15-mlu590/`.
