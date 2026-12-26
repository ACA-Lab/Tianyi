# FLUX.2 Klein Blueprint Wireframe

The runner passes the full RGB source directly to Klein with the unchanged instruction. The selected adapter runs at weight 1 with model CPU offload. Accept the gated base-model license before running. The selected checkpoint in the LoRA collection is the blueprint/wireframe variant. The run used 4 steps, guidance 1 and a CPU generator seeded per fixture.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/klein_blueprint_wireframe/run.sh \
  --image /workspace/tianyi/models/klein_blueprint_wireframe/castle.jpg \
  --prompt 'dvr_wf_style, render this building as a blueprint.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_blueprint_wireframe
```

The single-A100 run used Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216) · [Adapter revision](https://huggingface.co/DeverStyle/Flux.2-Klein-Loras/tree/96237bf014e53e2baf24e3b756cdf20c4ca18953)

Archived run `M000489-edit-03` generated and scored 50 images. Its ImgEdit Judge mean was **4.05/5 (0.810)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
