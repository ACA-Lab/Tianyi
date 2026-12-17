# HY-OmniWeaving HLWQ Q5

[HY-OmniWeaving Q5](https://huggingface.co/caiovicentino1/HY-OmniWeaving-HLWQ-Q5/tree/9157544bcb44075e98c41de7a012160ac766b846) is a 5-bit release of Tencent's video model. This example generates a 49-frame video from a text prompt at 848 × 480 and 16 fps.

## Prepare the cache

On an A100, run the publisher's Q5 conversion once. The [weight loader](../../../models/hy_omniweaving_hlwq_q5/weights.py) downloads the packed weights and reconstructs the transformer, text encoder and Qwen checkpoints. Reserve about 100 GB in `HF_HOME` and share that directory with the MLU host. Skip the second command if the math tables are already cached.

```bash
bash scripts/run_a100.sh a100-cu124-omniweaving python -m tianyi.models.hy_omniweaving_hlwq_q5.weights
bash scripts/run_a100.sh a100-cu124-omniweaving python -m scripts.build_mlu590_sincos
```

## Inference

One MLU590 runs 30 Euler steps with guidance 6 and flow shift 7. The [sampling settings](../../../models/hy_omniweaving_hlwq_q5/config.json) are shared with A100.

```bash
bash tianyi/platforms/MLU_590/hy_omniweaving_hlwq_q5/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hy_omniweaving_hlwq_q5
```

The evaluator generates 15 clips with seeds 42–56 and reports the mean across 16 [VBench dimensions](../../../../evaluation/vbench_t2v/README.md).
