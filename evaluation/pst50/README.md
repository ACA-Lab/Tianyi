# PST50 paired editing

Each of the 50 requests uses the original Rec.709 content image and its designer-selected style reference from PST50. The two inputs retain their original order, with seeds 42 through 91. The runner downloads the numbered PNG pairs from `content_709` and `paired_style` and records their SHA-256 values. The PST50 authors provide the images under CC BY 4.0. [Dataset](https://huggingface.co/datasets/zrgong/PST50/tree/6ed86e34c37c558a0b2401d52f06603d619472e1) · [SA-LUT project and authors](https://github.com/Ry3nG/SA-LUT) · [License](https://creativecommons.org/licenses/by/4.0/)

For each model, `pst50.json` contains its editing instruction and the named roles used by the Judge. The Judge sees the content image, reference and generated image and grades style fidelity, content preservation and rendering quality. The normalized score divides the 50-item mean by five. [Judge and aggregation protocol](../imgedit/README.md)
