# SCAIL-2 Q6_K on MetaX C500

SCAIL-2 animates a reference subject from an RGB driving video. The
workflow uses SAM 3.1 to track the subject and build the driving masks.
It runs six Euler steps and generates 33 frames at 512 × 896 and 16 fps.

Run from the repository root with the shared C500 image and an allocated
render node.

Example inputs · [sample-request.jsonl](../../../models/scail2_q6_k/sample-request.jsonl) · [full-person.jpg](../../../models/scail2_q6_k/full-person.jpg) · [full-person-motion.mp4](../../../models/scail2_q6_k/full-person-motion.mp4)

```sh
tianyi/platforms/MUXI_C500/scail2_q6_k/run.sh \
  --requests /workspace/tianyi/models/scail2_q6_k/sample-request.jsonl
```

The launcher downloads the pinned SCAIL-2 checkpoint, SAM 3.1, Wan 2.1
components, and the LightX2V LoRA on first use.
[SCAIL-2 weights](https://huggingface.co/realrebelai/SCAIL-2_GGUF/tree/16e572157fbc2ffa76782dd5134a9262dc1a40cf) · [SAM 3.1 weights](https://huggingface.co/Comfy-Org/sam3.1/tree/7bb8374780a725b4353ed31f3a9395c9742b5621)

```sh
python3 -m evaluation.scail2_xdance.evaluate_MUXIC500
```

The evaluator generates one clip per frozen X-Dance pair and measures
DINO subject consistency on CPU.
[Evaluation](../../../../evaluation/scail2_xdance/README.md)
