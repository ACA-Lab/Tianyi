# JoyAI-Echo Surgical FP8 on MLU590

[JoyAI-Echo Surgical](https://huggingface.co/joeygambino/joyai-echo-ltx23-echoVid-ltxAud-surgical/tree/b660e79258fe746b40abdfbb8f47cf10a9dae384) combines JoyAI-Echo video generation with the LTX-2.3 audio model. The [A100 workflow](../../../models/joyai_echo_surgical/workflow.json) generates a 33-frame clip at 640 × 384 and 24 fps using eight DMD steps.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the FP8 checkpoint from Hugging Face and the full [Gemma 3 12B IT](https://modelscope.cn/models/google/gemma-3-12b-it) encoder from ModelScope. The [multishot nodes](https://github.com/jlucasmcrell/joyai-echo-multishot-patch/tree/7968f3be590fd19b4748f05e0d3cf7b31ada89da) load the checkpoint in BF16 and move the transformer blocks to the card as needed.

```sh
bash tianyi/platforms/MLU_590/joyai_echo_surgical/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/echo.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model joyai_echo_surgical
```

[VBench T2V](../../../../evaluation/vbench_t2v/) generates 15 clips with seeds 42–56 and averages 16 video metrics. Ten run on MLU590. DINO, GRiT and AMT cover the [other six](config.json) on CPU. The MP4 includes audio, which VBench excludes from the score.
