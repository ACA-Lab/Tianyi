# FLUX.2 Klein Anything to Real Characters

The runner passes the full RGB source directly to Klein with the unchanged instruction. The selected adapter runs at weight 0.8 with sequential CPU offload. Accept the gated base-model license before running. The run used 8 steps, guidance 1 and a CPU generator seeded per fixture.

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/klein_real_characters/run.sh \
  --image /workspace/tianyi/models/klein_real_characters/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_real_characters
```

The single-A100 run used Diffusers 0.39.0 and Transformers 4.51.3. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216) · [Adapter revision](https://huggingface.co/WarmBloodAban/Flux2_Klein_Anything_to_Real_Characters/tree/5c522b0ff574a0276e20f9d7b62dcf683fbbba1b)

Archived run `M002223-edit-05` generated and scored 50 images. Its ImgEdit Judge mean was **3.89/5 (0.778)**. The 14 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
