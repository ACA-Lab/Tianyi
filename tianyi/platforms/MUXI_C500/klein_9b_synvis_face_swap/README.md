# FLUX.2 Klein 9B Face Swap on MetaX C500

The [V5 LoRA](https://huggingface.co/ilkerzgi/face-swap/tree/d83f416b5015e0d59a7714c55dc8eea59ae27da8)
transfers the face from the first synthetic portrait to the person in the
second. The [A100 configuration](../../../models/klein_9b_synvis_face_swap/config.json)
uses the step-800 adapter at weight 1, BF16 and sequential CPU offload.

## Inference

[Build the shared image and select one card](../README.md#setup). Request
access to [FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
and export `HF_TOKEN` for the first download. From the repository root,
prepare the Syn-Vis pairs and run the first pair with its fixed instruction.

```sh
python3 -m evaluation.synvis_faces.evaluate_MUXIC500 --model klein_9b_synvis_face_swap --phase prepare
export TIANYI_OUTPUT_DIR="$PWD/outputs/klein_9b_synvis_face_swap/synvis_faces50_muxic500"
head -n 1 "$TIANYI_OUTPUT_DIR/requests.jsonl" > "$TIANYI_OUTPUT_DIR/first.jsonl"
bash tianyi/platforms/MUXI_C500/klein_9b_synvis_face_swap/run.sh --requests /outputs/first.jsonl
```

The script resizes both RGB images to 512 × 512 and generates
`images/m890-face-001.png` in the output directory using 25 steps,
guidance 2.5 and CPU seed 42.

## Evaluation

Run all [50 Syn-Vis pairs](../../../../evaluation/synvis_faces/README.md)
with seeds 42–91 and score each result with the ImgEdit Judge.

```sh
python3 -m evaluation.synvis_faces.evaluate_MUXIC500 --model klein_9b_synvis_face_swap
```
