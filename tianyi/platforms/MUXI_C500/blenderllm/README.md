# BlenderLLM on MetaX C500

BlenderLLM turns a text instruction into a Python script that models objects in Blender with `bpy`. Tianyi uses the same published checkpoint, BF16 inference and greedy decoding with up to 512 new tokens on C500 and A100. The inference command saves the raw response. [BlenderLLM weights](https://huggingface.co/FreedomIntelligence/BlenderLLM/tree/095b8f8cdc606b59afa3128805aea233c1ba77b0)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Run inference from the repository root. The first run downloads the weights from Hugging Face into the local cache.

```bash
bash tianyi/platforms/MUXI_C500/blenderllm/run.sh \
    --prompt "Place a cube on a plane" --output /outputs/blenderllm/cube.txt
```

Run [CADBench evaluation](../../../../evaluation/cadbench/README.md) to generate scripts for ten fixed instructions and measure how many execute in Blender 4.0.2.

```bash
python3 evaluation/cadbench/evaluate_MUXIC500.py
```
