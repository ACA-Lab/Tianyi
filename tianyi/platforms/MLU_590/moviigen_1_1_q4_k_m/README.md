# MoviiGen1.1 Q4_K_M on MLU590

[MoviiGen1.1 Q4_K_M](https://huggingface.co/wsbagnsv1/MoviiGen1.1-GGUF/tree/4d5d13fca60d24c5604693ef7ab0c06ef786a4f1)
is a quantized text-to-video model. The [A100 workflow](../../../models/moviigen_1_1_q4_k_m/workflow.json)
pairs it with Wan 2.1’s UMT5 text encoder and VAE. It uses 40 UniPC steps,
CFG 5 and shift 5 to generate 81 frames at 1280 × 720 and 16 fps.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads all three weights from Hugging Face. Fused attention
keeps the 81-frame sequence on one MLU590. The VAE decodes the video in
tiles before FFmpeg encodes the MP4.

```bash
tianyi/platforms/MLU_590/moviigen_1_1_q4_k_m/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one video per
prompt for 15 prompts with seeds 42–56. The 16-dimension mean was **0.722411** on MLU590 and **0.721555** on A100.
The MLU590 run scored aesthetic quality and background consistency on the card
and the other 14 dimensions on CPU.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model moviigen_1_1_q4_k_m
```
