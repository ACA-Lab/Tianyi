# HSRD single-subject appearance proxy

The input shows HSR0027, Body 006, with crossed arms. LHM reconstructs a canonical Gaussian avatar. Its front render is compared to Body 004, a different scan of the same person and clothing with the arms down. This measures a single subject's 2D appearance across poses. The pose, lighting and background can affect the score. Training-set overlap for this subject is unknown.

| Model | Input count | Archived front-view CLIP cosine |
| --- | ---: | ---: |
| LHM-1B native | 1 | 0.7159239649772644 |
| LHM-1B-HF | 1 | 0.7188012599945068 |

The archived PLY and front-view PNG hashes provide separate comparisons for reconstruction and rendering.

| Model | Gaussian PLY SHA-256 | Front PNG SHA-256 |
| --- | --- | --- |
| LHM-1B native | `edc996c21b5be8f447c1e873768373a9d7e3296614de1ea8d35c2385d9080de2` | `cc83bfbd03efe635386f1e934d2029680f3fcf1446a8415dfb392b7b93b54ae9` |
| LHM-1B-HF | `917341c1f7e5a8e18f3abe49ab843dc8c40556072c9e3159d5e14f9fadb80039` | `2f5cd37ebad95e632b5827483a708693bc08230f893969a264a73614b0497d6a` |

From the repository root, after preparing the licensed inputs described in the model README, run the selected protocol.

```bash
python3 evaluation/hsrd_appearance/evaluate.py --model lhm_1b
python3 evaluation/hsrd_appearance/evaluate.py --model lhm_1b_hf
```

Both commands use seed 42 on one A100. Each writes a 40,000-splat PLY, four 640 × 640 renders, masks, square foreground crops and `metrics.json` under `outputs/<model>/hsrd-appearance/`. The front, left, back and three-quarter cameras use a vertical field of view of 45°. BiRefNet predicts a mask at 1024 × 1024. The probability map is bilinearly resized to the image dimensions and thresholded at 0.30. The tight foreground box is composited on white and padded to a square. The six cropped images are embedded together with OpenAI CLIP ViT-L/14. The primary score is the dot product of the L2-normalized front-render and Body 004 reference embeddings. The remaining views and the input-to-reference comparison are saved as supplemental results. [CLIP snapshot](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

## Image attribution

Digital Reality Lab, *HSRD-100: 100 High-Quality 3D Human Scans Dataset from HumanScanRepository*. The evaluator downloads the Body 004 and Body 006 LOD2 archives from the fixed public Hugging Face dataset revision. Their material is licensed under CC BY 4.0. `front_ymax.png` is derived from the textured Body 006 LOD2 mesh by projecting along +Y onto a white 1024 × 1024 image, using a scale fit of 78%. `HSR0027-Body-004-Square.jpg` is the dataset's original square rendering. The preparation step writes both images under `inputs/` and verifies their archived SHA-256 values before inference. The dataset revision, archive paths, selected members and expected output hashes are in `fixtures.json`. [Dataset and attribution](https://huggingface.co/datasets/digitalrealitylab/HSRD-100/tree/9cc5e9c138dd310dc88c95c80e5db0a3ecb7971a) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## MetaX C500

Prepare the shared C500 image and the licensed priors as described in the [LHM-1B C500 instructions](../../tianyi/platforms/MUXI_C500/lhm_1b/README.md), then run the native checkpoint on the same HSRD subject with seed 42.

```bash
python3 -m evaluation.hsrd_appearance.evaluate_MUXIC500
```

Select the separate Hugging Face checkpoint with `--model lhm_1b_hf`. Both checkpoints use the same input and scorer.
