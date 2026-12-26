"""Guide FLUX.1-dev with Canny edges from a reference image on MLU590."""

from tianyi.platforms.MLU_590.xlabs_controlnet import run

if __name__ == "__main__":
    run("xlabs_flux_controlnet_canny_v3", __doc__)
