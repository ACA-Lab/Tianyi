# FLUX.2 Klein 4B image editing

The A100 runner loads the released BF16 pipeline with model CPU offload. It passes each original RGB fixture as a single reference in the native image list and requests a 1024 × 1024 output. The FlowMatch Euler scheduler uses 4 steps, guidance 1.0 and the fixture’s CUDA seed. Diffusers 0.39.0 provides the scored pipeline implementation, with Transformers 4.56.0. [Model revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_4b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_4b_edit
```

Archived run `M000231-edit-14` generated and scored all 50 images. Its ImgEdit Judge mean was **4.12/5 (0.824)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
