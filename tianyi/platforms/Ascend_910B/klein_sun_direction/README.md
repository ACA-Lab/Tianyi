# FLUX.2 Klein 9B Sun Direction on Ascend 910B

Accept the [Klein 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and sign in to Hugging Face. Save the scene and lighting sphere in `outputs/`.

```bash
bash tianyi/platforms/Ascend_910B/klein_sun_direction/run.sh --image /outputs/scene.png /outputs/sphere.png --prompt 'Match the light direction on the sphere.' --output /outputs/edit.png
```

The [Poly Haven benchmark](../../../../evaluation/polyhaven_sun/) downloads 50 panoramas and extracts the sphere from the [author’s workflow](https://huggingface.co/eric-venti-seeds/Sun-Direction-Lora-Flux2Klein9B).

```bash
python3 -m evaluation.polyhaven_sun.evaluate_ascend910b --model klein_sun_direction
```
