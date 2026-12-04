# HY-OmniWeaving HLWQ Q5

The first run downloads the [Q5 release](https://huggingface.co/caiovicentino1/HY-OmniWeaving-HLWQ-Q5/tree/9157544bcb44075e98c41de7a012160ac766b846) and reconstructs its BF16 weights in the Hugging Face cache. Allow about 100 GB for the packed and reconstructed weights. The [Tencent generator](https://github.com/Tencent-Hunyuan/OmniWeaving/tree/8a741ab251939eff1f0ee25f3de59fbf7b8ac3fe) produces a 480p, 16:9 clip with 49 frames at 16 fps in 30 steps. Each clip uses one A100 with model offload.

```bash
bash tianyi/models/hy_omniweaving_hlwq_q5/run.sh \
    --prompt "A polar bear walks on sea ice" --seed 42 --output outputs/omniweaving/bear.mp4
```

The archived [VBench T2V](../../../evaluation/vbench_t2v/README.md) run scored **0.7773536930538872** across 16 dimensions on 15 prompts. The original run distributed the prompts across four GPUs, with one GPU per clip.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model hy_omniweaving_hlwq_q5
```
