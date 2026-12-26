# FLUX.2 Klein Real Characters on MetaX C500

The [Real Characters adapter](https://huggingface.co/WarmBloodAban/Flux2_Klein_Anything_to_Real_Characters) gives an illustrated character a photographic appearance.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Accept the [FLUX.2 Klein 9B terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and sign in to Hugging Face before the first run.

Example input · [avatar.png](../../../models/klein_real_characters/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_real_characters/run.sh \
  --image /workspace/tianyi/models/klein_real_characters/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/result.png
```

The pipeline uses a single RGB image, sequential CPU offload and BF16 weights. It renders a 512×512 image in 8 steps with guidance 1 and adapter weight 0.8.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits using the original images and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_real_characters
```
