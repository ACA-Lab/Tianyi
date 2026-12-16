# Wan2.1 T2V 14B StepDistill on MLU590

[LightX2V's four-step Wan2.1](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill) generates an 81-frame video at 832 × 480 and 16 fps. It uses the [A100 sampling settings](../../../models/lightx2v_wan21_cfg_distill/sampling.json) with timesteps 1000, 750, 500 and 250. The distilled model runs without classifier-free guidance.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once per cache. The first run downloads the checkpoint, text encoder and VAE from [Hugging Face](../../../models/lightx2v_wan21_cfg_distill/config.json). The MLU runs BF16 attention and keeps inactive weights in host memory.

```sh
bash tianyi/platforms/MLU_590/lightx2v_wan21_cfg_distill/run.sh \
    --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42 through 56. The mean over 16 dimensions was **0.708871** on MLU590 and **0.707477** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model lightx2v_wan21_cfg_distill
```
