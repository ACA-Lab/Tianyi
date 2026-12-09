# FLUX.1 Krea Dev on MetaX C500

FLUX.1 Krea Dev is a text-to-image model trained for natural-looking
images. C500 uses the same BF16 weights and model CPU offload as A100.
GenEval uses 1024 × 1024 output, 28 FlowMatch Euler steps, guidance 4.5
and a CPU generator. The launcher fetches the pinned weights from ModelScope.
[Published checkpoint on ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.1-Krea-dev)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_1_krea_dev/run.sh \
  --prompt 'a documentary photograph of a roadside flower stand in late afternoon' --seed 42 \
  --output /outputs/flux_1_krea_dev/flower_stand.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.94375** and A100 scored **0.91875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_krea_dev
```
