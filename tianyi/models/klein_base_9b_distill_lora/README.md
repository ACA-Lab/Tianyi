# FLUX.2 Klein Base 9B Distillation LoRA

The runner passes the full RGB source directly to Klein with the unchanged instruction. The selected adapter runs at weight 0.3 with model CPU offload. Accept the gated base-model license before running. The run used 50 steps, guidance 4 and a CUDA generator seeded per fixture.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/klein_base_9b_distill_lora/run.sh \
  --image /workspace/tianyi/models/klein_base_9b_distill_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_base_9b_distill_lora
```

The single-A100 run used Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Adapter revision](https://huggingface.co/vafipas663/flux2-klein-base-9b-distill-lora/tree/83dae95fef8b5bdd11fd503dab942e78d70c0931)

Archived run `M002136-edit-07` generated and scored 50 images. Its ImgEdit Judge mean was **3.76/5 (0.752)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
