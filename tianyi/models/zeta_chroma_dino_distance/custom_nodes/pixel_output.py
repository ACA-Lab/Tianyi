"""Convert the three-channel Zeta-Chroma pixel output into a ComfyUI image."""


class PixelLatentToImage:
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "convert"
    CATEGORY = "image"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)}}

    def convert(self, samples):
        pixels = samples["samples"].float()
        return (((pixels + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1),)


NODE_CLASS_MAPPINGS = {"TianyiPixelLatentToImage": PixelLatentToImage}
