# iMontage on MetaX C500

iMontage generates images and video from text and optional visual references.
This entrypoint runs its text-to-image mode. It uses the BF16 transformer,
FP16 text encoders and VAE, and model CPU offload. The benchmark generates
768 × 768 images with 50 FlowMatch Euler steps and guidance 6.
[iMontage checkpoint](https://huggingface.co/Kr1sJ/iMontage/tree/ce35ca99cea019e6efea7aa27810cef3ffaa7704)
[FastHunyuan components](https://huggingface.co/FastVideo/FastHunyuan/tree/7113d8031b751b8734bdc08d60d2cbe27b16dca2)

Use the shared C500 image and set MUXI_RENDER_DEVICE to the allocated render
node. The launcher downloads the pinned components on first use.

~~~sh
bash tianyi/platforms/MUXI_C500/imontage/run.sh \
  --prompt 'a photo of a clock on a kitchen wall' --seed 42 \
  --output /outputs/imontage/clock.png
~~~

The evaluation uses the same balanced 100-prompt GenEval subset as A100,
with seeds 42–141 in fixture order. C500 scored **0.76777** and A100 scored
**0.78738**. [GenEval protocol](../../../../evaluation/geneval/README.md)

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model imontage
~~~
