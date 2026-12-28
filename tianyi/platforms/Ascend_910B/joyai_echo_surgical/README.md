# JoyAI-Echo Surgical on Ascend 910B

The [FP8 checkpoint](https://huggingface.co/joeygambino/joyai-echo-ltx23-echoVid-ltxAud-surgical) and [Gemma 3 12B IT](https://modelscope.cn/models/google/gemma-3-12b-it) download on first use. The [workflow](../../../models/joyai_echo_surgical/workflow.json) generates 33 frames at 640 × 384 and 24 fps with an AAC audio track.

```bash
bash tianyi/platforms/Ascend_910B/joyai_echo_surgical/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/echo.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model joyai_echo_surgical
```

The 15 [VBench](../../../../evaluation/vbench_t2v/) prompts scored **0.611876** across 16 video dimensions. Keep the AIGC label and follow the [usage terms](https://github.com/jlucasmcrell/joyai-echo-multishot-patch/tree/7968f3be590fd19b4748f05e0d3cf7b31ada89da).
