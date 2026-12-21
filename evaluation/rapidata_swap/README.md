# Rapidata photographic face and scene pairs

The benchmark pairs 50 distinct face crops with 50 different, single-person target photographs selected from Rapidata’s identity-drift feedback dataset. The image identities, parquet row groups and expected SHA-256 values are pinned in `pairs.json`. The loader reads the requested columns and row groups from the fixed public release. Two target scenes originally came from the dataset viewer’s JPEG rendering. The loader recreates those exact JPEG bytes from the original release’s images and verifies their digests. [Rapidata release](https://huggingface.co/datasets/Rapidata/multi-step-image-edit-identity-drift-human-feedback-benchmark/tree/8544081da40cb3715c337a1f412c6c0f7119f90a)

The original photographs carry individual CC0, CC BY and CC BY-SA licenses. The upstream face crops and edits are licensed under CC BY-SA 4.0. The benchmark creates a new unpaired selection. Each run exports `attribution.json` with the title, author, credit line, source URL and license for every selected photograph. [Original photo credits](https://huggingface.co/datasets/Rapidata/multi-step-image-edit-identity-drift-human-feedback-benchmark/blob/8544081da40cb3715c337a1f412c6c0f7119f90a/ATTRIBUTION.md)

The Judge sees the face reference, the second photograph and the generated result with the task-specific role descriptions and replacement rubric. The normalized score divides the 50-item mean by five. [Judge and scoring](../imgedit/README.md)

## MetaX C500

Complete the [Smart Character Swap setup](../../tianyi/platforms/MUXI_C500/klein_smart_character_swap/README.md) and run from the repository root.

```sh
python3 -m evaluation.rapidata_swap.evaluate_MUXIC500 --model klein_smart_character_swap
```

The command downloads the 50 fixed pairs, generates one image per pair and scores all 50 edits with ImgEdit Judge. The default output directory is `outputs/klein_smart_character_swap/rapidata_swap50_muxic500`. Use `--phase prepare`, `--phase generate` or `--phase score` to run each stage separately.
