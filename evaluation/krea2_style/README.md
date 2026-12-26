# Krea 2 style reference evaluation

The benchmark generates one image per prompt on the first 100 GenEval prompts
with the same author reference image and seeds 42–141 on both platforms.
GenEval checks whether the generated objects match the prompt. Style fidelity
is assessed qualitatively. [GenEval protocol](../geneval/README.md)

~~~sh
python3 -m evaluation.krea2_style.evaluate
python3 -m evaluation.krea2_style.evaluate_MUXIC500
~~~

A100 scored **0.38750** and C500 scored **0.38125**. Both commands download
the fixed reference PNG. The C500 evaluation uses the shared C500 image and
the render node selected by MUXI_RENDER_DEVICE.
