# Kontext Make Person Real

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `make this person look real` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/fofr/kontext-make-person-real/tree/8ed2dc7dbde132f8d4393fd1586aa5f2e90998f1) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/kontext_make_person_real/run.sh \
  --image /workspace/tianyi/models/kontext_make_person_real/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kontext_make_person_real
```

Archived run `M000680-edit-283` generated and scored all 50 images. Its ImgEdit Judge mean was **3.49/5 (0.698)**. The 20 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
