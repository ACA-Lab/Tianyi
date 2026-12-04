# BlenderLLM

The A100 run uses one GPU, BF16 and greedy decoding with up to 512 new tokens. The inference command saves the model's raw response. [Model weights](https://huggingface.co/FreedomIntelligence/BlenderLLM/tree/095b8f8cdc606b59afa3128805aea233c1ba77b0)

```bash
bash tianyi/models/blenderllm/run.sh --prompt "Place a cube on a plane" \
    --output /outputs/blenderllm/cube.txt
python3 evaluation/cadbench/evaluate.py
```

Evaluation selects the first five Simulative and first five Wild cases in dataset order. Each extracted script runs in an isolated Blender 4.0.2 container. The archived execution success rate is **0.9** (9/10). The metric measures execution, without assessing geometry or instruction adherence. [CADBench data](https://huggingface.co/datasets/FreedomIntelligence/CADBench/tree/62ab9da214eb305d41229a69c91df75b9d4f543e)
