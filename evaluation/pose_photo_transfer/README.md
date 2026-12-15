# Pose transfer from photographs

The first reference is a synthetic Syn-Vis portrait. The second shows the requested pose. The fixed pairs use 39 Shisei mannequins and 11 VITON-HD photos. The mannequin and portrait filenames follow the Matching Pose collection. The 11 replacements are listed by one-based position in `viton_substitutions.json`. The loader obtains the original VITON-HD JPEGs from verified byte ranges in the official archive. Reto Wyss released the individual Syn-Vis images under CC0 and their compilation under CC BY-SA 4.0. Shisei images are CC0. VITON-HD restricts use to noncommercial research. [Syn-Vis](https://huggingface.co/datasets/retowyss/Syn-Vis-v0/tree/100262732989e77f38cd831d70a376a93735006a) · [Shisei license](https://github.com/wquguru/shisei/blob/26522a708c77088eda4631327b15d8d05f6281c0/LICENSE-images) · [VITON-HD terms](https://github.com/shadow2496/VITON-HD#license)

Each model supplies the recorded instruction and scoring rubric. Seeds run from 42 through 91. The Judge receives the identity portrait, pose photograph and edited image in that order, with the fixed text. These independently assembled pairs have no ground-truth edited image. [Judge and aggregation](../imgedit/README.md)

## MetaX C500

Follow the [AnyPose setup](../../tianyi/platforms/MUXI_C500/anypose/README.md#inference)
for two render nodes and the lookup table. From the repository root, run

```sh
python3 -m evaluation.pose_photo_transfer.evaluate_MUXIC500 --model anypose
```

The runner downloads the paired images, generates 50 edits on two cards
and scores them on the first card with ImgEdit Judge. Results are written
to `outputs/anypose/pose_photo_transfer50_muxic500/`.
