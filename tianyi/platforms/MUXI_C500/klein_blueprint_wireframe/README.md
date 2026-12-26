# FLUX.2 Klein Blueprint Wireframe on MetaX C500

This LoRA adapts FLUX.2 Klein 9B to edit an image in a blueprint or wireframe style. The C500 launcher passes the RGB source directly to the pipeline and uses the shared A100 settings of BF16, four denoising steps, guidance 1, and LoRA weight 1. [Base checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216) · [LoRA collection](https://huggingface.co/DeverStyle/Flux.2-Klein-Loras/tree/96237bf014e53e2baf24e3b756cdf20c4ca18953)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set the allocated device with `MUXI_RENDER_DEVICE`, and accept the base model license on Hugging Face before downloading.

Example input · [castle.jpg](../../../models/klein_blueprint_wireframe/castle.jpg)

~~~sh
tianyi/platforms/MUXI_C500/klein_blueprint_wireframe/run.sh \
  --image /workspace/tianyi/models/klein_blueprint_wireframe/castle.jpg \
  --prompt 'dvr_wf_style, render this building as a blueprint.' \
  --seed 42 --output /outputs/blueprint.png
~~~

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) uses the same 50 source images, instructions and per-sample CPU seeds as A100.

~~~sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_blueprint_wireframe
~~~
