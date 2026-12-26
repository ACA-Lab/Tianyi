# JoyAI-Echo GGUF on MLU590

JoyAI-Echo generates a video and its soundtrack from one prompt. The [GGUF workflow](../../../models/joyai_echo_gguf/workflow.json) pairs a Q4_K_M diffusion transformer with a Q8_0 Gemma encoder. The first run downloads the six [model files](https://huggingface.co/realrebelai/JoyAI-Echo_GGUF/tree/e3c0bff88ada1b6b45a1814e8493de67baa5d936) from Hugging Face.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The audio and video samplers share the A100 noise sequence. For an empty cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```sh
bash tianyi/platforms/MLU_590/joyai_echo_gguf/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/echo.mp4
```

The MP4 contains 25 frames at 768 × 512 and 24 fps, with a 48 kHz AAC soundtrack. The node uses the vocoder’s native rate even though the workflow requests 24 kHz.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model joyai_echo_gguf
```

[VBench T2V](../../../../evaluation/vbench_t2v/) uses 15 prompts and seeds 42–56. The MLU generates each clip. The CPU scorer averages 16 visual metrics and excludes the audio track. The reference means were 0.61071 on A100 and 0.61058 on MLU590.
