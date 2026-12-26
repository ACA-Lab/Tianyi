# Character replacement with paired targets

The benchmark uses 38 person-replacement examples from the StableLlama training split followed by 12 H3 Character Swap validation examples. The manifest preserves the source IDs, order, instructions and file hashes for the original source, character reference and paired target. Seeds run from 42 to 91. [StableLlama dataset and MIT license](https://huggingface.co/datasets/stablellama/change_eye_face_head_person/tree/953f6eabae78fcfad7e1e1fb002c3a0ff7aff527) · [H3 Character Swap and Apache-2.0 license](https://huggingface.co/datasets/NTdote/H3-Character-Swap-v1/tree/9adf340caa0d74157cc28ec356e3b03255aea9c5)

Generation receives the source and character reference. The Judge receives the source, character reference, paired target and generated output in that order, along with the original instruction. It rates prompt compliance, visual naturalness, and physical and detail integrity. The 50 per-image means are rounded before aggregation. [ImgEdit Judge and scoring](../imgedit/README.md)

H3 Character Swap credits Akatz Labs and incorporates material from VIDGEN-1M. The dataset repositories provide their upstream attribution and provenance. This repository records the selection. Input files are downloaded directly from the fixed dataset revisions. [H3 NOTICE](https://huggingface.co/datasets/NTdote/H3-Character-Swap-v1/blob/9adf340caa0d74157cc28ec356e3b03255aea9c5/NOTICE) · [VIDGEN-1M](https://huggingface.co/datasets/Fudan-FUXI/VIDGEN-1M)

## MetaX C500

Build the [shared image](../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The evaluator downloads the
50 examples from Hugging Face and runs [Monochrome Charachange](../../tianyi/platforms/MUXI_C500/qwen_monochrome_charachange/README.md)
with the source image first and the character reference second.

```sh
python3 -m evaluation.character_replacement.evaluate_MUXIC500 --model qwen_monochrome_charachange
```
