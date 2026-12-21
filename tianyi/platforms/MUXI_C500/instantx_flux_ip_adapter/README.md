# InstantX FLUX IP-Adapter on MetaX C500

[InstantX](https://huggingface.co/InstantX/FLUX.1-dev-IP-Adapter) uses SigLIP
to encode a reference image into 128 tokens that guide FLUX.1-dev alongside
the text prompt. C500 uses the [A100 settings](../../../models/instantx_flux_ip_adapter/config.json)
and adjusts how T5 and SigLIP accumulate BF16 projections.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from
ModelScope and the adapter and SigLIP from Hugging Face.
Save the [mosaic](https://huggingface.co/InstantX/FLUX.1-dev-IP-Adapter/resolve/e44c6d889c951cac03ac806991e8d46c9ce1ddba/assets/images/2.png)
or your own reference image as `outputs/reference.png`.

```sh
bash tianyi/platforms/MUXI_C500/instantx_flux_ip_adapter/run.sh \
  --image /outputs/reference.png --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

Both platforms use 12 steps at 512 × 768, guidance 3.5 and adapter scale 0.7.
The author's standalone generator defaults to 24 steps.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) automatically loads the author's
mosaic for the first 100 prompts and seeds 42–141. The score measures how well the
images follow the prompts under that fixed reference.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model instantx_flux_ip_adapter
```
