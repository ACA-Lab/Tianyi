# HyperNetworkCollection v2 · 1l52ve

Generate an image with the collection’s `1l52ve.pt` variant at strength 1 on Stable Diffusion 1.5. The single-A100 workflow uses 512 × 512 images, Euler with the normal schedule, 30 steps and CFG 7. The launcher downloads the base checkpoint from ModelScope and the hypernetwork from Hugging Face. [Hypernetwork](https://huggingface.co/WarriorMama777/HyperNetworkCollection_v2/tree/03fe22ac665db10005c24f8b429d7df6f0094aaa) · [Base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318)

```bash
GPU_ID=0 tianyi/models/hypernetwork_collection_1l52ve/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/hypernetwork.png
```

```bash
python3 evaluation/geneval/evaluate.py --model hypernetwork_collection_1l52ve
```

The archived run passed 78 of 80 single-object prompts and 5 of 20 two-object prompts, yielding a category mean of **0.6125** for this variant. [GenEval protocol](../../../evaluation/geneval/README.md)
