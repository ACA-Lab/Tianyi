# JoyAI-Echo GGUF

```sh
tianyi/models/joyai_echo_gguf/run.sh --prompt "a person swimming in ocean" --output /outputs/echo.mp4
python3 -m evaluation.vbench_t2v.evaluate --model joyai_echo_gguf
```

The publisher's ComfyUI workflow loads the Q4_K_M DiT and Q8_0 Gemma encoder on one A100 per clip. It generates 768 × 512 video at 24 fps with 25 frames and 24 kHz audio. The archived batch distributed independent clips across workers.

Run `M001681-joyecho-gguf-t2v15-20261126` scored **0.6107056196698664** on the 15 frozen VBench prompts. The score covers 16 video dimensions. [Weights and license](https://huggingface.co/realrebelai/JoyAI-Echo_GGUF/tree/e3c0bff88ada1b6b45a1814e8493de67baa5d936) · [VBench protocol](../../../evaluation/vbench_t2v/README.md)
