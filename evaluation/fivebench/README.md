# FiVE-Bench

Lucy-Edit-Dev (M000473) uses 100 clips from [FiVE-Bench](https://huggingface.co/datasets/LIMinghan/FiVE-Fine-Grained-Video-Editing-Benchmark), licensed CC BY-NC 4.0. The fixture records the original clip and annotation order across the six edit categories. Inference uses one A100 per video. The archived run split the clips across two A100s.

```bash
scripts/run_a100.sh a100-cu124-fivebench python -m evaluation.fivebench.evaluate \
  --output runs/lucy-edit-dev
```

The evaluator downloads the pinned data and weights, generates the clips, and writes per-video scores and their macro means. Pass `--predictions` to score existing clips named `000.mp4` through `099.mp4`. Frame metrics use stride 8.

| Archived metric | Score |
| --- | ---: |
| PSNR, unedited region (dB) | 23.4780836951 |
| MSE, unedited region | 0.00891190233 |
| SSIM, unedited region | 0.8117026464 |
| CLIP, target prompt | 26.3339940380 |
| CLIP, edited region | 20.6910878137 |

## MetaX C500

Build the [shared C500 image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. Run inference and CPU evaluation with the same FiVE-Bench clips, prompts and seeds as A100.

~~~bash
python3 -m evaluation.fivebench.evaluate_MUXIC500
~~~

To score existing videos, pass `--predictions` with the host directory containing `000.mp4` through `099.mp4`.
