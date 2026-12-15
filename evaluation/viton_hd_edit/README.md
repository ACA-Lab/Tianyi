# VITON-HD garment extraction and try-on

The protocols use the same 50 VITON-HD test photographs. CATVTON extraction and try-on both consume matching agnostic masks. CATVTON try-on, Krea outfit transfer and FASHN VTON also use the unpaired garment assigned in `pairs.json`. The dataset is available for research under CC BY-NC 4.0. The original image copyrights remain with their owners. [VITON-HD project and license](https://github.com/shadow2496/VITON-HD) · [Official dataset archive](https://drive.google.com/file/d/1tLx8LRp-sxDp0EcYmYoV_vXdSc-jJ79w/view)

The loader fetches only each required member’s compressed byte range from the original 4,867,271,627-byte ZIP and verifies the decoded file’s SHA-256. The archive’s SHA-256 is `813fe241d64a6d7b3119cde50c8f71a767809989701d74eea404652ed8ce02df`. Input images, masks and clothing are placed under the run’s `inputs` directory.

The garment extraction Judge sees the person, the agnostic mask and the predicted garment. For CATVTON try-on it sees the person, mask, unpaired garment and predicted clothed person. For Krea outfit transfer and FASHN VTON it sees the person, unpaired garment and predicted clothed person. Each model provides its recorded rubric and editing instruction. The protocols aggregate three integer ratings per generated image, then divide the 50-item mean by five. [Judge and scoring](../imgedit/README.md)

## MetaX C500

Run FASHN VTON 1.5 on the same person and unpaired garment references as A100. [C500 inference setup](../../tianyi/platforms/MUXI_C500/fashn_vton_15/README.md)

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model fashn_vton_15
```

Run CATVTON-FLUX beta on the same person, agnostic mask and unpaired garment as A100. [C500 inference setup](../../tianyi/platforms/MUXI_C500/catvton_flux_beta/README.md)

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model catvton_flux_beta
```

[CAT-Tryoff-Flux on C500](../../tianyi/platforms/MUXI_C500/cat_tryoff_flux/README.md)
uses the 50 person and agnostic mask pairs with seeds 42–91. ImgEdit Judge
receives the person, the mask and the extracted garment in that order.
The supplemental crop is saved separately and excluded from scoring.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model cat_tryoff_flux
```

Run Leffa on two person images per pair. The first provides the pose and the second provides the appearance. [C500 inference setup](../../tianyi/platforms/MUXI_C500/leffa/README.md)

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model leffa
```

Kontext Try-On uses the same 50 person, mask and unpaired garment inputs as
A100. The ImgEdit Judge scores prompt compliance, visual naturalness and
physical detail. [C500 inference setup](../../tianyi/platforms/MUXI_C500/kontext_tryon/README.md)

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model kontext_tryon
```

[IDM-VTON on C500](../../tianyi/platforms/MUXI_C500/idm_vton/README.md) uses
the same 50 unpaired examples, garment descriptions and seeds 42–91 as A100.
The evaluator reads the person, garment, mask and DensePose images from
[VITON-HD](https://github.com/shadow2496/VITON-HD). ImgEdit Judge uses the
mask and DensePose as conditions and scores the generated image for prompt
compliance, visual naturalness and physical detail.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model idm_vton
```

[Krea 2 Outfit Transfer on C500](../../tianyi/platforms/MUXI_C500/krea2_outfit_transfer/README.md)
uses the same 50 person and garment pairs as A100. ImgEdit Judge receives
the original instruction followed by the person, garment and generated
image. It scores instruction compliance, visual naturalness and physical
consistency. The normalized mean was 0.624 on C500 and 0.638 on A100.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model krea2_outfit_transfer
```

[IMAGDressing-v1 on C500](../../tianyi/platforms/MUXI_C500/imagdressing/README.md)
generates upper-body masks from the person photos and uses seeds 42–91.
The Judge scores each of the 50 outputs against the person and the unpaired
garment. The mean was 2.94/5 on C500 and 2.91/5 on A100.

```sh
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model imagdressing
```
