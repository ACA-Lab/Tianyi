"""Build the 100 fixed 256×256 heightmap references from five USGS GeoTIFFs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.warp import Resampling, reproject
from torch.hub import download_url_to_file

FIXTURE = Path(__file__).with_name("tiles.json")


def convert_tile(source, tile, outputs):
    low, high = tile["elevation_range"]
    with rasterio.open(source) as raster:
        for (west, north), output in zip(tile["windows"], outputs, strict=True):
            elevation = np.full((800, 800), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(raster, 1),
                destination=elevation,
                src_transform=raster.transform,
                src_crs=raster.crs,
                src_nodata=raster.nodata,
                dst_transform=Affine(10, 0, west, 0, -10, north),
                dst_crs=tile["crs"],
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
                num_threads=2,
            )
            valid = np.isfinite(elevation)
            if valid.mean() < 0.99:
                raise ValueError(f"{tile['id']} at {west}, {north} has over 1% nodata")
            data = np.where(valid, elevation, low)
            gray = np.rint(np.clip((data - low) / (high - low), 0, 1) * 255)
            image = Image.fromarray(gray.astype(np.uint8))
            image.resize((256, 256), Image.Resampling.LANCZOS).save(output)


def prepare_references(directory):
    directory.mkdir(parents=True, exist_ok=True)
    position = 0
    with TemporaryDirectory(prefix="usgs-3dep-", dir=directory.parent) as work:
        for tile in json.loads(FIXTURE.read_text()):
            count = len(tile["windows"])
            outputs = [
                directory / f"reference_{i:03d}.png"
                for i in range(position, position + count)
            ]
            position += count
            if all(path.is_file() for path in outputs):
                continue
            source = Path(work) / f"{tile['id']}.tif"
            download_url_to_file(tile["url"], str(source), hash_prefix=tile["sha256"])
            rendered = [Path(work) / path.name for path in outputs]
            convert_tile(source, tile, rendered)
            for image, output in zip(rendered, outputs, strict=True):
                image.replace(output)
            source.unlink()
