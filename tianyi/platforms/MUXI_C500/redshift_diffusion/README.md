# Redshift Diffusion on MetaX C500

[Redshift Diffusion](https://huggingface.co/nitrosocke/redshift-diffusion/tree/80837fe18df05807861ab91c3bad3693c9342e4c) is
a Stable Diffusion model fine-tuned on 3D artwork. This 512 × 512 release
uses the [A100 configuration](../../../models/redshift_diffusion/config.json)
with FP16, 50 PNDM steps, guidance 7.5 and a CPU generator.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference),
set `MUXI_RENDER_DEVICE` to the assigned render node and run from the
repository root. The first run downloads the model from Hugging Face. Use
`redshift style` in a custom prompt to request the model’s 3D rendering style.

~~~sh
bash tianyi/platforms/MUXI_C500/redshift_diffusion/run.sh \
  --prompt 'redshift style a wooden cabin in a snowy forest' --seed 42 \
  --output /outputs/redshift_diffusion/cabin.png
~~~

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unchanged
prompts and seeds 42–141. It averages single-object and two-object accuracy.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model redshift_diffusion
~~~
