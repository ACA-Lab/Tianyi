# CoInteract on Ascend 910B

The runner downloads [CoInteract](https://huggingface.co/georgexin/cointeract), [Wan2.2 S2V](https://huggingface.co/Wan-AI/Wan2.2-S2V-14B) and the [audio encoder](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn). The [example CSV](../../../models/cointeract/cointeract-example/demo.csv) pairs speech and prompts with person and product images.

```sh
bash tianyi/platforms/Ascend_910B/cointeract/run.sh \
    --csv /workspace/tianyi/models/cointeract/cointeract-example/demo.csv \
    --data-dir /workspace/tianyi/models/cointeract/cointeract-example
```

The evaluator downloads the [first official demo](https://github.com/luoxyhappy/CoInteract/tree/8858e65e93d68f59c1bbb384720e4ff250b1b978/examples/demos) and generates 16 frames at 480 × 832 and 25 fps. The mean over nine VBench dimensions was **0.613761**. The demo has no human-action label.

```sh
python3 -m evaluation.cointeract_vbench.evaluate_ascend910b
```
