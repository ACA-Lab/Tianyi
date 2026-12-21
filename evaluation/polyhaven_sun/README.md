# Sun-direction editing on Poly Haven panoramas

The 50 scenes use CC0 overcast HDR panoramas from Poly Haven. `photos.json` records each creator, download URL and original and projected file hashes. The loader projects a 1024 × 768 view at zero longitude, with a vertical field of view of 60 degrees. It applies gamma 2.4 and scales the 99th percentile of positive values to 0.9 before clipping. [Poly Haven HDRIs and attribution](https://polyhaven.com/hdris) · [CC0 license](https://polyhaven.com/license)

All scenes use the same lighting sphere, extracted without modification from node 174 of the pinned author workflow. The Judge compares the source scene, sphere and output using the frozen adjustment rubric. It scores prompt compliance, visual seamlessness, and physical and detail fidelity. Seeds run from 42 through 91. [Author workflow](https://huggingface.co/eric-venti-seeds/Sun-Direction-Lora-Flux2Klein9B/blob/d9e7e4e2e82094b17155f5654ac3330f91ae449a/workflow/Sun_direction_flux_2_klein_9b.json) · [ImgEdit scoring](../imgedit/README.md)

## MetaX C500

Follow the [model setup](../../tianyi/platforms/MUXI_C500/klein_sun_direction/README.md#inference), then run from the repository root.

```sh
python3 -m evaluation.polyhaven_sun.evaluate_MUXIC500 --model klein_sun_direction
```

The command prepares the 50 scenes, generates one edit per scene and scores each scene, sphere and edit together. To prepare the inputs alone, append `--phase prepare`. The sphere is saved as `outputs/klein_sun_direction/polyhaven_sun50_muxic500/inputs/sphere.png`.

The Judge averages three scores per edit, rounds to two decimals and divides the overall mean by five. C500 scored 0.200 and A100 scored 0.204. Both scores are near the minimum of 0.200. Only the Cambridge scene differed, with 1/5 on C500 and 2/5 on A100 in each dimension.
