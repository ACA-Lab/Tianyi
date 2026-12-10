# LHM-1B-HF

This loads the official 1,361-tensor Hugging Face checkpoint. The Sapiens and ArcFace parameters omitted from this checkpoint retain their initialization from the frozen official priors. The native pipeline reconstructs a 40,000-splat canonical human avatar in float32 on one NVIDIA A100. [Model release](https://huggingface.co/3DAIGC/LHM-1B-HF/tree/92372582f660066b9f1b9513860744357265b3d5)

## Inference and evaluation

Prepare the licensed upstream software and human-model priors, then run from the repository root. The inference entry retrieves the target checkpoint from its frozen Hugging Face revision. The evaluation command downloads its HSRD data from the Digital Reality Lab release and prepares both frozen images automatically. [Prepare the LHM priors](../lhm_priors.md)

Example input · [full-person.jpg](full-person.jpg)

```bash
tianyi/models/lhm_1b_hf/run.sh --image /workspace/tianyi/models/lhm_1b_hf/full-person.jpg --output /outputs/lhm_1b_hf.ply --seed 42
python3 evaluation/hsrd_appearance/evaluate.py --model lhm_1b_hf
```

The archived single-subject front-view CLIP cosine was **0.7188012599945068**. Its reference is a different scan of the same subject in a different pose. [Protocol and data attribution](../../../evaluation/hsrd_appearance/)
