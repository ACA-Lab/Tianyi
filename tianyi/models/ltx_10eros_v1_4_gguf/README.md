# LTX 2.3 10Eros v1.4 GGUF

The Q4_K_M workflow generates 33 frames at 576 × 320 and 24 fps. VBench scores only the video. Visual review found prompt mismatches and unrequested sexualized adult imagery in two outputs. [Model release](https://huggingface.co/vantagewithai/LTX2.3-10Eros-1.4-GGUF/tree/87173d335a0467cb3b5a13c6de07593c2b0920b2) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx_10eros_v1_4_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_10eros_v1_4_gguf/sample.mp4
```

The full 15-video subset scored **0.6269737068757112** across 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx_10eros_v1_4_gguf
```
