# VBVR-LTX 2.3 on Ascend 910B

Generate 33 frames at 576 × 320 with 48 kHz audio. The first run downloads [LTX-2.3](https://modelscope.cn/models/DiffSynth-Studio/LTX-2.3-Repackage), [Gemma 3](https://modelscope.cn/models/google/gemma-3-12b-it-qat-q4_0-unquantized) and the [VBVR LoRA](https://huggingface.co/Video-Reason/VBVR-LTX2.3-diffsynth).

```bash
tianyi/platforms/Ascend_910B/vbvr_ltx23/run.sh \
    --image /workspace/tianyi/models/vbvr_ltx23/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/vbvr-ltx23.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model vbvr_ltx23
```
