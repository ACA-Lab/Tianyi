# ProtoThing 200 on MetaX C500

ProtoThing 200 is a Stable Diffusion 1.5 merge for illustrated scenes. Its
[Hugging Face repository](https://huggingface.co/NiteStormz/ProtoThing_200/tree/2fe0c2ab8010ff64ed6883d3a297cf045cdb4f19)
contains several merges. The [A100 configuration](../../../models/protothing_200/config.json)
selects `ProtoThing_200_pruned.safetensors` and the
[SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope. Both download on first use.

## Inference

Use the shared `tianyi:muxic500` image and set `MUXI_RENDER_DEVICE` to your card's
render node. Both platforms use the checkpoint's FP16 CLIP encoder, U-Net and VAE.
The default output is 512 × 512 with 50 DDIM steps, guidance 7.5 and an empty
negative prompt.

```sh
bash tianyi/platforms/MUXI_C500/protothing_200/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/protothing_200/bench.png
```

## Evaluation

Generate one image per prompt for the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md).
The CPU generator uses seeds 42–141 on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protothing_200
```
