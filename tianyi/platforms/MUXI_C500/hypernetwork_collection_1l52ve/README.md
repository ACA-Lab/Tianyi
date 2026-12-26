# 1l52ve HyperNetwork on MetaX C500

The 1l52ve hypernetwork modifies the attention layers of Stable Diffusion 1.5. The shared A100 workflow uses the 1l52ve weights at strength 1, 512 × 512 output, 30 Euler steps, the normal scheduler, and guidance 7. [HyperNetwork collection](https://huggingface.co/WarriorMama777/HyperNetworkCollection_v2/tree/03fe22ac665db10005c24f8b429d7df6f0094aaa) · [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the checkpoint and the selected hypernetwork on first use.

~~~sh
tianyi/platforms/MUXI_C500/hypernetwork_collection_1l52ve/run.sh \
  --prompt 'an illustration of a fox beside a lake' --seed 42 --output /outputs/fox.png
~~~

The [GenEval evaluation](../../../../evaluation/geneval/README.md) measures object presence on the same 100 prompts used by A100. Scores apply to the 1l52ve variant.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hypernetwork_collection_1l52ve
~~~
