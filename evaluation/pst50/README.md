# PST50 paired editing

The style and color-grade tests use each Rec.709 content image with its designer-selected style reference. The light migration test pairs the same sources with reference indices offset by 25, wrapping after 50. This evaluates transfer of light and tone without paired ground truth. The content image always precedes the reference, with seeds 42 through 91. The runner downloads the numbered PNG pairs from `content_709` and `paired_style` and records their SHA-256 values. The PST50 authors provide the images under CC BY 4.0. [Dataset](https://huggingface.co/datasets/zrgong/PST50/tree/6ed86e34c37c558a0b2401d52f06603d619472e1) · [SA-LUT project and authors](https://github.com/Ry3nG/SA-LUT) · [License](https://creativecommons.org/licenses/by/4.0/)

For each model, `pst50.json` contains its editing instruction and the named roles used by the Judge. The Judge sees the content image, reference and generated image and grades style fidelity, content preservation and rendering quality. The normalized score divides the 50-item mean by five. [Judge and aggregation protocol](../imgedit/README.md)

## MUXI C500

Build the shared image and set `MUXI_RENDER_DEVICE` using the [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md). For [color grading](../../tianyi/platforms/MUXI_C500/qwen_2511_color_grade_transfer/README.md),
the Judge sees the original, its paired reference and the edited result in
that order. Run the command for the desired transfer task.

```sh
python3 -m evaluation.pst50.evaluate_MUXIC500 --model qwen_light_migration
python3 -m evaluation.pst50.evaluate_MUXIC500 --model qwen_2511_style_transfer
python3 -m evaluation.pst50.evaluate_MUXIC500 --model qwen_2511_color_grade_transfer
```

Requests, edited images and Judge scores are written to `outputs/<model>/pst50_muxic500/`.
