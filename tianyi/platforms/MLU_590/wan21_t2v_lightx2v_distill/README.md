# Wan2.1 T2V LightX2V Step Distill on MLU590

[LightX2V's distilled Wan2.1 14B](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v/tree/14734f864b35505d8abf94dcca65b96642fa618f/distill_models) turns a prompt into 81 frames at 832 × 480 and 16 fps. The [A100 configuration](../../../models/wan21_t2v_lightx2v_distill/config.json) uses four DMD2 steps, guidance 1 and shift 5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once per cache. The first run downloads the distilled weights, text encoder, tokenizer and VAE from Hugging Face. The MLU runs BF16 attention with PyTorch SDPA. Inactive transformer blocks stay in host memory.

```sh
bash tianyi/platforms/MLU_590/wan21_t2v_lightx2v_distill/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_step.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on MLU590. The mean over 16 dimensions was **0.711937** on MLU590 and **0.711687** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_t2v_lightx2v_distill
```
