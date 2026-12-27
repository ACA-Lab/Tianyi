# BlenderLLM on Ascend 910B

[BlenderLLM](https://huggingface.co/FreedomIntelligence/BlenderLLM) writes Python code for a CAD instruction. Inference saves the text without running it.

```sh
bash tianyi/platforms/Ascend_910B/blenderllm/run.sh --prompt 'Create a cylindrical candle.' --output /outputs/candle.txt
python3 evaluation/cadbench/evaluate_ascend910b.py
```

[CADBench](https://huggingface.co/datasets/FreedomIntelligence/CADBench) measures execution success in Blender 4.0.2. Nine of ten scripts ran on both platforms. The evaluator stops on an unfamiliar script. Inspect it before adding its SHA256 to the [reviewed list](../../../../evaluation/cadbench/reviewed_ascend910b.json).
