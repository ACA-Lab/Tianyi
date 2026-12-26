# Sulphur 2 Base Q4_K_M on MLU590

[Sulphur 2 Base](https://huggingface.co/Abiray/Sulphur-2-base-GGUF) generates video with synchronized audio from a text prompt. The two stages share the [A100 workflow](../../../models/abiray_sulphur_2_q4_k_m/workflow.json). Euler ancestral CFG++ runs eight steps at the initial resolution. LCM refines the upscaled result in three steps.

## Inference

Use the shared MLU590 image and the [A100 math tables](../../../../scripts/build_mlu590_sincos.py) in `$HF_HOME/tianyi/a100-sincos`. The runner downloads the [five model files](../../../models/abiray_sulphur_2_q4_k_m/config.json) from Hugging Face on first use.

```sh
bash tianyi/platforms/MLU_590/abiray_sulphur_2_q4_k_m/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The seed controls the first stage. The second stage always uses 42. Each video has 241 frames at 24 fps and a resolution of 1344 × 768.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model abiray_sulphur_2_q4_k_m
```

The runner generates 15 clips on MLU590 with seeds 42–56. It scores them on CPU in the same image using the [VBench protocol](../../../../evaluation/vbench_t2v/README.md). The 16-dimension mean was 0.576565 on MLU590 and 0.569649 on A100.
