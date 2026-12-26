# Krea 2 Turbo Style Reference on MetaX C500

This LoRA conditions Krea 2 Turbo on a reference image to guide the style
of the generated image. C500 uses the shared A100 pipeline, BF16 weights
and model CPU offload. The benchmark uses 512 × 512 output, eight steps,
guidance 0 and a CPU generator.
[Base model](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)
[Style adapter](https://huggingface.co/ostris/krea2_turbo_style_reference/tree/269e1e4266b89bbabdc64a4f8cebfa0b7254078a)

Use the shared C500 image and set MUXI_RENDER_DEVICE to the allocated
render node. Obtain access to the base weights on Hugging Face and set
HF_TOKEN.

Example input · [flux-clay.jpg](../../../models/krea2_style_reference/flux-clay.jpg)

~~~sh
bash tianyi/platforms/MUXI_C500/krea2_style_reference/run.sh \
  --image /workspace/tianyi/models/krea2_style_reference/flux-clay.jpg \
  --prompt 'a white yeti reading a book' \
  --seed 42 --output /outputs/yeti.png
~~~

Run the 100-prompt GenEval benchmark with the fixed author reference.
C500 scored **0.38125** and A100 scored **0.38750**.
[Evaluation protocol](../../../../evaluation/krea2_style/README.md)

~~~sh
python3 -m evaluation.krea2_style.evaluate_MUXIC500
~~~
