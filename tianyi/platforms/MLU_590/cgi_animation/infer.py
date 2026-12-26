"""Generate an image with the CGI Animation embedding on MLU590."""

from tianyi.platforms.MLU_590.sd21_textual_inversion import run

if __name__ == "__main__":
    run("cgi_animation", __doc__)
