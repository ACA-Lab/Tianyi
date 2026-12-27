# Unsloth LTX-2 Dev Q4_K_M on Ascend 910B

The [Unsloth release](https://huggingface.co/unsloth/LTX-2-GGUF) provides the Q4_K_M transformer and 34 audio and video connector tensors in separate files. The [workflow](../../../models/unsloth_ltx2_dev_q4/workflow.json) uses the [LTX-2 autoencoders](https://huggingface.co/Lightricks/LTX-2) and [FP4 Gemma](https://huggingface.co/Comfy-Org/ltx-2).

```sh
bash tianyi/platforms/Ascend_910B/unsloth_ltx2_dev_q4/run.sh --prompt 'A swimmer dives into the sea. Waves break on the shore.' --seed 42 --output /outputs/unsloth_ltx2_dev_q4.mp4
```

[VBench](../../../../evaluation/vbench_t2v/) scores the video stream of all 15 clips. Each has 33 frames at 576 × 320 and 24 fps.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model unsloth_ltx2_dev_q4
```
