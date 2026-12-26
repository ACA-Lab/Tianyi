# LHM-1B-HF on MetaX C500

LHM reconstructs a 40,000-splat human avatar from one image. This variant loads the author's Hugging Face checkpoint. Like A100, it initializes the Sapiens and ArcFace parameters from the shared priors. [Model release](https://huggingface.co/3DAIGC/LHM-1B-HF/tree/92372582f660066b9f1b9513860744357265b3d5)

Follow the [LHM C500 setup](../lhm_1b/README.md) for the shared image, licensed priors and render node.

Example input · [full-person.jpg](../../../models/lhm_1b_hf/full-person.jpg)

```bash
bash tianyi/platforms/MUXI_C500/lhm_1b_hf/run.sh \
  --image /workspace/tianyi/models/lhm_1b_hf/full-person.jpg --seed 42 \
  --output /outputs/avatar.ply
```

The [HSRD evaluation](../../../../evaluation/hsrd_appearance/README.md) compares a front render with a reference scan of the same person in a different pose.

```bash
python3 -m evaluation.hsrd_appearance.evaluate_MUXIC500 --model lhm_1b_hf
```
