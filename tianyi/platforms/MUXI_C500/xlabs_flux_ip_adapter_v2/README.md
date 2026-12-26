# XLabs FLUX IP-Adapter v2 on MetaX C500

This model conditions FLUX.1-dev on a reference photograph and a text prompt. It projects the reference image into 16 tokens. The shared A100 preset uses a BF16 backbone with model CPU offload, 768 × 768 output, 30 steps, guidance 4, true guidance 3, and IP-Adapter strength 1.5. [IP-Adapter weights](https://huggingface.co/XLabs-AI/flux-ip-adapter-v2/tree/d1507fa7314df9f7dbe30a1e9659e5e634a58464) · [CLIP vision encoder](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set the allocated device with `MUXI_RENDER_DEVICE`.

Example input · [bench.jpg](../../../models/xlabs_flux_ip_adapter_v2/bench.jpg)

~~~sh
tianyi/platforms/MUXI_C500/xlabs_flux_ip_adapter_v2/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_ip_adapter_v2/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
~~~

The [GenEval evaluation](../../../../evaluation/geneval/README.md) generates 100 images using the same COCO references and prompts as A100. The score averages object detection accuracy for the single-object and two-object categories.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_ip_adapter_v2
~~~
