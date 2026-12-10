# Wan-Dancer 14B

Wan-Dancer animates a source image with text and music. The archived evaluation used two A100s per process, 48 global steps and 24 local steps. It used the first five seconds of the author's K-pop track for each request and saved 144 frames at 720 × 1280 and 30 fps.

Example input · [full-person.jpg](full-person.jpg)

```bash
GPU_ID=0,1 bash tianyi/models/wan_dancer/run.sh --image /workspace/tianyi/models/wan_dancer/full-person.jpg \
    --prompt "A person turns and raises both arms" --output /outputs/dance.mp4
GPU_ID=0,1 python3 -m evaluation.vbench_i2v.evaluate --model wan_dancer
```

The archived 15-pair run scored **0.659116** across all ten VBench-I2V dimensions. [Author code and soundtrack](https://github.com/Wan-Video/Wan-Dancer/tree/e6c87a94ec733230dac15b924c015f6e6501e618) · [Publisher weights](https://huggingface.co/Wan-AI/Wan-Dancer-14B/tree/85ce88dd8d025459dcf0fe93982d6da8b9002957) · [VBench-I2V](../../../evaluation/vbench_i2v/README.md)
