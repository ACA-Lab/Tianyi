# LHM-1B

This loads the native step_060000 weights and configuration from the indexed LHM-1B.tar. Its 2,134 tensors include the Sapiens and ArcFace encoder weights. The native pipeline reconstructs a 40,000-splat canonical human avatar in float32 on one NVIDIA A100. [Model release](https://huggingface.co/3DAIGC/LHM/tree/5730e2d4559091657c3cd3fe248ced49efb1607f)

## Inference and evaluation

Prepare the licensed upstream software and human-model priors, then run from the repository root. The inference entry retrieves the target checkpoint from its frozen Hugging Face revision. Put your single-person input at `outputs/person.png` for the inference example. The evaluation command downloads its HSRD data from the Digital Reality Lab release and prepares both frozen images automatically. [Prepare the LHM priors](../lhm_priors.md)

```bash
tianyi/models/lhm_1b/run.sh --image /outputs/person.png --output /outputs/lhm_1b.ply --seed 42
python3 evaluation/hsrd_appearance/evaluate.py --model lhm_1b
```

The archived single-subject front-view CLIP cosine was **0.7159239649772644**. Its reference is a different scan of the same subject in a different pose. [Protocol and data attribution](../../../evaluation/hsrd_appearance/)
