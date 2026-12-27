# QuantStack LTX-2 Dev Q8_0 on Ascend 910B

[QuantStack Q8_0](https://huggingface.co/QuantStack/LTX-2-GGUF) uses the audio and video connectors from [LTX-2](https://huggingface.co/Lightricks/LTX-2) and the [FP4 Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2).

```sh
bash tianyi/platforms/Ascend_910B/quantstack_ltx2_dev_q8/run.sh --prompt 'A swimmer dives into the sea. Waves break on the shore.' --seed 42 --output /outputs/quantstack_ltx2_dev_q8.mp4
```

[VBench](../../../../evaluation/vbench_t2v/) scores the video stream of all 15 clips. Each has 33 frames at 576 × 320 and 24 fps.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model quantstack_ltx2_dev_q8
```
