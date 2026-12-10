# HyperNetwork Collection 1l52ve

The 1l52ve variant applies a hypernetwork to the Stable Diffusion 1.5
attention layers. The shared ComfyUI workflow uses strength 1.0, Euler
with the normal schedule, 30 steps, CFG 7 and 512 × 512 output. The
launcher downloads the pinned hypernetwork and SD 1.5 checkpoint.
[Hypernetwork](https://huggingface.co/WarriorMama777/HyperNetworkCollection_v2/tree/03fe22ac665db10005c24f8b429d7df6f0094aaa) ·
[SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318)

```sh
bash tianyi/platforms/MLU_590/hypernetwork_collection_1l52ve/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

GenEval uses the same first 100 public prompts as the A100 run. The
shared scorer runs on CPU. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hypernetwork_collection_1l52ve
```
