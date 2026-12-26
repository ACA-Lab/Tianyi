# OminiControl subject_512 on MLU590

[OminiControl](https://github.com/Yuanshi9815/OminiControl/tree/65d929e390a3f785b11e71344de082bb58a2c527) places a reference object in a scene described by a prompt. It uses the [subject_512 adapter](https://huggingface.co/Yuanshi/OminiControl/tree/f482fe8e333f8ce325e1300613f72a042b1a7d9b) with FLUX.1-dev.

## Inference

Accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev) and set `HF_TOKEN` before the first download.

Example input · [mug.png](../../../models/ominicontrol_subject/mug.png)

```bash
bash tianyi/platforms/MLU_590/ominicontrol_subject/run.sh \
  --image /workspace/tianyi/models/ominicontrol_subject/mug.png --seed 42 \
  --output /outputs/ominicontrol.png \
  --prompt 'A product photograph of the reference object on a wooden tabletop.'
```

The sampler uses BF16, 24 steps at 512 × 512, text guidance 3.5 and image guidance 1.5.

## Evaluation

```bash
python3 evaluation/ominicontrol_gso30/evaluate_MLU590.py --model ominicontrol_subject
```

The [GSO-30 benchmark](../../../../evaluation/ominicontrol_gso30) downloads the Google Scanned Objects views and generates one image per object on MLU590. DINOv2-large compares each result with 15 other views per object on CPU. Both platforms ranked the correct object first in **25 of 30** cases. This subset is exploratory because overlap with the training data is unknown.
