# FLUX.2 Klein Schematic Relative Depth

The formal run loads the relative-depth adapter from the schematic LoRA collection on Klein Base 9B. It passes the complete RGB fixture directly to the edit pipeline with the original instruction. It uses 512 × 512 output, 20 steps, guidance 4 and a CPU generator. This ImgEdit Judge score measures the model on the shared editing tasks.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/klein_schematic_depth/run.sh \
  --image /workspace/tianyi/models/klein_schematic_depth/castle.jpg \
  --prompt 'Show the depth of the castle and its surroundings.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_schematic_depth
```

The single-A100 run used BF16, an adapter weight of 1, sequential CPU offload, Diffusers 0.39.0 and Transformers 4.56.0. The 22 base pipeline files match the scored ModelScope release. Accept the gated base-model license before running. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Adapter revision](https://huggingface.co/nomadoor/flux-2-klein-9B-schematic-lora/tree/27ca2a030c4a1228dc74e5f570c717d540e35337)

Archived run `M001368-edit-01` generated and scored 50 images. Its ImgEdit Judge mean was **3.05/5 (0.610)**. The eight responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
