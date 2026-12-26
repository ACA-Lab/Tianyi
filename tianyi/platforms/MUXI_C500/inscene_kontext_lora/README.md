# InScene Kontext LoRA on MetaX C500

InScene generates a new view of the scene in a reference image. The shared BF16 pipeline crops the input to a 512 × 512 square, adds the InScene prompt prefix and runs 20 denoising steps with guidance 3.5. The first run downloads the pinned [InScene LoRA](https://huggingface.co/peteromallet/Flux-Kontext-InScene/tree/b49f4c12b2e5e28ab6c7283c1a4e1eced0e728a) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [kitchen-00.jpg](../../../models/inscene_kontext_lora/kitchen-00.jpg)

```sh
bash tianyi/platforms/MUXI_C500/inscene_kontext_lora/run.sh \
  --image /workspace/tianyi/models/inscene_kontext_lora/kitchen-00.jpg \
  --prompt 'Show the kitchen from a closer angle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model inscene_kontext_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model inscene_kontext_lora --phase generate
```

Share or copy `outputs/inscene_kontext_lora/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model inscene_kontext_lora --phase score --a100-judge
```

The accepted C500 run scored **0.686** on the same 50 samples as A100, which scored **0.690**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
