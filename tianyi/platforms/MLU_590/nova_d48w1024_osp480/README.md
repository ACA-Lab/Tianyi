# NOVA D48W1024 OSP480 on MLU590

[BAAI’s NOVA](https://huggingface.co/BAAI/nova-d48w1024-osp480/tree/1e66007b8ad15409cb2094950d1c99173a533099) predicts a video in groups of visual tokens. It decodes nine latent frames into a 33-frame clip at 768 × 480 and 12 fps.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The runner downloads the weights from Hugging Face. The host prepares the token order and noise, and one MLU590 runs the FP16 model. The [A100 configuration](../../../models/nova_d48w1024_osp480/config.json) sets 128 autoregressive steps, 100 DDPM steps and guidance 5.

```bash
bash tianyi/platforms/MLU_590/nova_d48w1024_osp480/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/nova.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42 through 56. The mean across 16 dimensions was **0.669686** on MLU590 and **0.650439** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model nova_d48w1024_osp480
```
