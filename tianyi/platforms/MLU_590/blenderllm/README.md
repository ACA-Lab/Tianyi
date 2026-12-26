# BlenderLLM on MLU590

[BlenderLLM](https://huggingface.co/FreedomIntelligence/BlenderLLM/tree/095b8f8cdc606b59afa3128805aea233c1ba77b0)
is a Qwen2.5-Coder-7B model fine-tuned to write Blender Python scripts from
natural language. Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
with Blender 4.0.2 before running either command.

## Inference

One MLU590 runs greedy decoding in BF16 for up to 512 new tokens. The model
downloads from Hugging Face on first use. The command saves the raw response
to `outputs/blenderllm/cube.txt`.

```bash
bash tianyi/platforms/MLU_590/blenderllm/run.sh --prompt "Place a cube on a plane" \
    --output /outputs/blenderllm/cube.txt
```

## CADBench

```bash
python3 evaluation/cadbench/evaluate_MLU590.py --model blenderllm
```

The evaluator downloads [CADBench](https://huggingface.co/datasets/FreedomIntelligence/CADBench/tree/62ab9da214eb305d41229a69c91df75b9d4f543e)
and takes the first five Simulative and first five Wild instructions in file
order. Each extracted script runs in an isolated Blender container without
network or accelerator access. The archived run passed 9 of 10 cases. This score
measures whether the scripts run, without checking the resulting geometry.
See `outputs/blenderllm/cadbench-mlu590/metrics.json` for the result.
