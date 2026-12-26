# FLUX.2 Klein 9B Sun Direction on MetaX C500

The [Sun Direction LoRA](https://huggingface.co/eric-venti-seeds/Sun-Direction-Lora-Flux2Klein9B) uses the highlights and shadows on a reference sphere to relight an outdoor photo. The C500 follows the [A100 workflow](../../../models/klein_sun_direction/workflow.json) with four Euler steps, CFG 1 and LoRA strength 1.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and [select a C500](../README.md#setup). Accept the [FLUX.2 Klein 9B terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and sign in to Hugging Face. The first run downloads the weights.

Pass the scene first and the lighting sphere second. To use the author's sphere, run the [dataset preparation step](../../../../evaluation/polyhaven_sun/README.md#metax-c500).

Example inputs · [castle.jpg](../../../models/klein_sun_direction/castle.jpg) · [light-sphere.png](../../../models/klein_sun_direction/light-sphere.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_sun_direction/run.sh \
  --image /workspace/tianyi/models/klein_sun_direction/castle.jpg \
          /workspace/tianyi/models/klein_sun_direction/light-sphere.png \
  --prompt 'Match the lighting direction shown on the sphere.' \
  --seed 42 --output /outputs/relit.png
```

## Evaluation

```sh
python3 -m evaluation.polyhaven_sun.evaluate_MUXIC500 --model klein_sun_direction
```

The [Poly Haven evaluation](../../../../evaluation/polyhaven_sun/README.md#metax-c500) scores 50 edits with the ImgEdit Judge.
