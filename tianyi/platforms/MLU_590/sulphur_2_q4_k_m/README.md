# Sulphur 2 Q4_K_M on MLU590

The [aman5g release](https://huggingface.co/aman5g/Sulphur-2-base-GGUF) pairs a quantized video transformer with the LTX-2.3 audio and video decoders. The [A100 workflow](../../../models/sulphur_2_q4_k_m/workflow.json) runs eight Euler ancestral CFG++ steps, doubles the latent resolution and refines it in three LCM steps.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The runner downloads [five pinned files](../../../models/sulphur_2_q4_k_m/config.json) from Hugging Face. The prompt and seed control the first stage. Refinement always uses seed 42.

```sh
bash tianyi/platforms/MLU_590/sulphur_2_q4_k_m/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

The MP4 contains synchronized audio and 241 frames at 1344 × 768 and 24 fps.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sulphur_2_q4_k_m
```

The evaluator generates 15 clips on MLU590 with seeds 42–56 and scores them on CPU in the same container. The mean across [16 VBench dimensions](../../../../evaluation/vbench_t2v/README.md) was 0.576565 on MLU590 and 0.569649 on A100.
