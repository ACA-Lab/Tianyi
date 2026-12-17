# SCAIL-2 SAT on MLU590

[SCAIL-2](https://github.com/zai-org/SCAIL-2) animates a reference image using a driving pose sequence. The SAT runner splits the [14B checkpoint](https://huggingface.co/zai-org/SCAIL-2) across two MLU590 cards. It uses BF16, 50 rectified-flow steps, shift 5 and guidance 4.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). Put the reference image and mask (`ref.png`, `ref_mask.png`) and the driving pose and mask (`rendered_v2.mp4`, `rendered_mask_v2.mp4`) in `outputs/dance/`. The runner downloads the weights from Hugging Face and reads the frame rate from the pose video.

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/scail2_sat/run.sh \
  --condition /outputs/dance --prompt 'A person performs a dance' \
  --seed 42 --output /outputs/dance.mp4
```

## Evaluation

```bash
MLU_CARDS=0,1 python3 evaluation/scail2_sat_xdance/evaluate_MLU590.py --model scail2_sat
```

The evaluator downloads 15 [X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance) pairs, builds masks with SAM2 Hiera-Large and samples one 33-frame clip per pair. It writes the videos and the mean of ten VBench-I2V scores to `outputs/scail2_sat/xdance/`.
