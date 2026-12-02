# LTX 2.3 Dev GGUF

Generate a clip on one A100.

```sh
bash tianyi/models/ltx23_dev_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_dev_gguf/sample.mp4
```

The archived workflow sampled 33 frames at 576 × 320 with 30 steps and CFG 4. It encodes the output at 24 fps. [Model release](https://huggingface.co/QuantStack/LTX-2.3-GGUF/tree/4b420da2a92451eaeec5cd44e769007198acff88) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_dev_gguf
```

All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.629118**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)
