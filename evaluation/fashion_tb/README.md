# Fashion-TB virtual try-on

The fixed selection contains the first 50 eligible entries in Fashion-TB’s ordered `test_unpair_mild` split. Each entry specifies a person, a separate top and a separate bottom. The target outfit differs from the person's original outfit. The loader fetches the 91 distinct original JPEGs by HTTP range from the authors’ ZIP and checks each file against its frozen SHA-256. The photographs are available for noncommercial use under CC BY-NC 4.0. [Fashion-TB dataset and terms](https://github.com/soonchanpark/WGF-VITON#dataset)

The model directory supplies the frozen instructions and rubric. The three-reference protocol presents the person, top, bottom and edited image to the Judge. The composite protocol presents one board with the person above the garments, followed by the edited image. There is no paired photograph of the requested outfit on that person. [Judge and aggregation](../imgedit/README.md)

## MetaX C500

FoxBaze Qwen Edit uses the composite protocol. The evaluation command builds
the 50 boards from the authors' dataset, runs inference on C500 and scores
the original boards and edited images with the ImgEdit Judge.
[FoxBaze inference](../../tianyi/platforms/MUXI_C500/qwen_tryon_alpha/README.md)

```sh
python3 -m evaluation.fashion_tb.evaluate_MUXIC500 --model qwen_tryon_alpha
```

[FLUX.2 Klein virtual try-on](../../tianyi/platforms/MUXI_C500/klein_virtual_tryon/README.md)
uses the three-reference protocol. The command downloads the same 91 photos,
generates 50 outfits with the recorded instructions and sends each result
to the Judge with the person, top and bottom photos. The normalized mean
includes all 50 responses, including those with score-order warnings.

```sh
python3 -m evaluation.fashion_tb.evaluate_MUXIC500 --model klein_virtual_tryon
```
