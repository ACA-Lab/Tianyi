# InfiniteYou

InfiniteYou uses the FLUX AES Stage 2 checkpoint with the reference portrait's
identity. The single-A100 route uses BF16 with CPU offload, 864 × 1152 outputs,
30 steps, and guidance scale 3.5. The launcher downloads the base weights from
ModelScope and the adapter and face detector from Hugging Face.

Example input · [reference.jpg](reference.jpg)

```bash
bash tianyi/models/infiniteyou/run.sh --image /workspace/tianyi/models/infiniteyou/reference.jpg \
    --prompt "A person wearing a blue jacket in a sunlit street." \
    --seed 42 --output outputs/portrait.png
python3 -m evaluation.geneval.evaluate --model infiniteyou
```

The evaluator generates the first 100 [GenEval prompts](../../../evaluation/geneval/README.md)
with the author's reference portrait. The native run `M000295-t2i-37` scored
**0.90**, averaging single-object accuracy of 1.00 and two-object accuracy of
0.80.

[Author code and reference](https://github.com/bytedance/InfiniteYou/tree/aaa6ea5f75ba2ff58b9025fa7df45e4a139ed717) · [Model weights](https://huggingface.co/ByteDance/InfiniteYou/tree/8cb2ef6a573b70595de9e7c127de0c01e8833f61)
