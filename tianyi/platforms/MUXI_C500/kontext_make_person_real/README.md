# Kontext Make Person Real on MetaX C500

Kontext Make Person Real applies a LoRA to FLUX.1 Kontext to turn illustrated people into photorealistic portraits. It uses the same BF16 pipeline as A100, with a 512 × 512 center crop, 20 denoising steps and guidance 3.5. The first run downloads the pinned [LoRA](https://huggingface.co/fofr/kontext-make-person-real/tree/8ed2dc7dbde132f8d4393fd1586aa5f2e90998f1) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [avatar.png](../../../models/kontext_make_person_real/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/kontext_make_person_real/run.sh \
  --image /workspace/tianyi/models/kontext_make_person_real/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

On C500, prepare the 50 [ImgEdit](../../../../evaluation/imgedit/README.md)
inputs and generate one edit per instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_make_person_real --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_make_person_real --phase generate
```

Share or copy `outputs/kontext_make_person_real/imgedit50_muxic500/` to the
same path on the A100 host. Run the ImgEdit Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_make_person_real --phase score
```

The Judge scored the C500 edits **0.712** and the A100 edits **0.698**.
