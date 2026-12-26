# InScene Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Make a shot in the same scene of` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/peteromallet/Flux-Kontext-InScene/tree/b49f4c12b2e5e28aab6c7283c1a4e1eced0e728a) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```sh
bash tianyi/models/inscene_kontext_lora/run.sh \
  --image /workspace/tianyi/models/inscene_kontext_lora/kitchen-00.jpg \
  --prompt 'Show the kitchen from a closer angle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model inscene_kontext_lora
```

The hosted adapter matches the [scored ModelScope revision](https://modelscope.cn/models/peteromallet/Flux-Kontext-InScene/files?Revision=02e0571d249682be03932ab89c3ec4fe7af9f730) byte-for-byte (SHA-256 `78f26cdce15edda0e522f600bf32acc4876a84380857846624dbbf57750f9fb8`).

Archived run `M001531-edit-09` generated and scored all 50 images. Its ImgEdit Judge mean was **3.45/5 (0.69)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
