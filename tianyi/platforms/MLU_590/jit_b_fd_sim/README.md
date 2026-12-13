# JiT-B FD-SIM on MLU590

[JiT-B FD-SIM](https://huggingface.co/shy0423/JiT-B-FD-SIM-bs1024) generates a 256 × 256 image from an ImageNet class label in one Euler step. The [FD-Loss sampler](https://github.com/Jiawei-Yang/FD-Loss) runs with BF16 autocast and CFG 1.

## Inference

```bash
bash tianyi/platforms/MLU_590/jit_b_fd_sim/run.sh --class-labels 0 10 --seed 42
```

The two PNGs use seeds 42 and 43. The first run requests the step 62500 checkpoint from Hugging Face. Anonymous downloads currently return HTTP 401. Set `HF_TOKEN` for an authorized account, or pass `--checkpoint /hf-cache/JiT-B_FD-SIM_bs1024_step62500.pth` to either command if you have the file in your Hugging Face cache directory.

## Evaluation

```bash
python3 evaluation/imagenet100/evaluate_MLU590.py --model jit_b_fd_sim
```

MLU590 generates one image for each class 0, 10, …, 990 using seeds 42–141. The shared image runs CPU Clean-FID against the [100 ImageNet validation images](../../../../evaluation/imagenet100/) and writes `outputs/jit_b_fd_sim/imagenet100-mlu590/metrics.json`.
