# Quick Start inputs and outputs

- `bench.jpg` shows the Qwen-Image Q6_K output for the GenEval prompt “a photo of a bench” with seed 42. [Model guide](../../tianyi/models/quantstack_qwen_image_q6_k/README.md)
- `castle.jpg` is ImgEdit sample 683. `flux-clay.jpg` shows the output from FLUX.2 Klein Base 4B with the ImgEdit prompt and seed 42. [ImgEdit dataset](https://huggingface.co/datasets/sysuyy/ImgEdit) · [Evaluation guide](../../evaluation/imgedit/README.md)
- `bear.jpg` is a CC0 photograph by Steve Hillebrand (U.S. Fish and Wildlife Service) bundled for image-to-video examples. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Brown-bear-eating-fish-in-river-1152x922.jpg)
- `ltx-distilled.gif` previews the published LTX-2.3 Distilled VBench output for sample `vbench-i2v-15-000` with seed 42. The archived run used the benchmark's bear image. [VBench protocol](../../evaluation/vbench_i2v/README.md) · [Bear image source](https://pixabay.com/zh/photos/brown-bear-predator-wild-beast-2514853/)
- `kitchen-00.jpg` and `kitchen-08.jpg` are two views of the same scene from the VGGT authors' example set. [Original views](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce/examples/kitchen/images) · [VGGT license](VGGT-LICENSE.txt)
- `vggt-camera-poses.png` plots the camera centers and viewing directions in `vggt-camera-poses.npz`, the eight-view result for CO3D sequence `598_91832_182436`. [Evaluation guide](../../evaluation/co3d_pose/README.md)

## More inference inputs

- `portrait.jpg` is NASA's public-domain photograph of Eileen Collins. The PNG variants serve fixed-size and grayscale inference examples. [Image source](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)
- The reduced, blurred and noisy bench images provide inputs for super-resolution, deblurring and denoising. `castle-mask.png` marks the editable region of the included castle image.
- The four mug images are synthetic views of one object with a transparent background. The normal map encodes camera-space directions. The instance map labels the mug as 1 and the background as 0.

The A100, C500 and MLU590 guides link to the same files in `tianyi/models/<model>/`. Run the commands from the repository root. The launchers mount the checkout at `/workspace`, so you can use the bundled inputs directly. For benchmark scores, follow the dataset instructions in the evaluation guide.

Some model guides include small derived or synthetic inputs for their inference examples. Edge and inpainting inputs come from the included bench image. Relighting uses the synthetic mug composited into the VGGT kitchen view. The QR code encodes `https://example.org/tianyi/qr-demo`. The digit, glyph and standing pose were drawn for these examples.

- The layout, lighting, clothing and line drawings are synthetic inputs. LTX-2 Depth Control uses 33 depth maps of a moving ball. LTX-2.3 Chinese Drama Canny uses 89 edge maps of a person walking past a courtyard.
- The full-length samples use NASA Johnson Space Center photographs [S63-01755](https://images.nasa.gov/details/S63-01755) and [JSC2000-02899](https://images.nasa.gov/details-JSC2000-02899). The images are resized. The portrait and full-length motion clips use crops from a still photograph.
- The English and Mandarin recordings are from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), validation IDs 1548 (`en_us`) and 1579 (`cmn_hans_cn`). The examples use the first five or seven seconds of each recording, respectively, as 16 kHz mono audio.
- The synthetic examples include illustrated scenes, moving masks, pose and landmark sequences, matched RGB and depth, a cube with corresponding camera matrices, and simulated medical images. The additional MV-DUSt3R kitchen images come from the [VGGT examples](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce/examples/kitchen/images) and were resized and re-encoded.
- CoInteract's demo speech, portrait and product image are from the [author's demo](https://github.com/luoxyhappy/CoInteract/tree/8858e65e93d68f59c1bbb384720e4ff250b1b978/examples/demos). The bundled CSV selects the first row. VOID's clip, mask and prompt are from the [author's lime example](https://github.com/netflix/void-model/tree/e3914f8f551dd4b880661991fd6b28cd1699a97a/sample/lime). Both examples include their upstream Apache 2.0 licenses.
- Asset Harvester uses two calibrated views and the matching masks from [NVIDIA’s Quick Start data](https://github.com/NVIDIA/asset-harvester/tree/fc581868172b284ca50a1fa70825e73769791713/data_samples/rectified_AV_objects/VRU_pedestrians/0d7b602f2da8c364), with the upstream Apache 2.0 license.
