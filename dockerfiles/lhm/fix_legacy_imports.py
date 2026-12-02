"""Update three legacy dependency paths in the isolated LHM Python environment."""

from importlib.metadata import distribution


def replace(package, relative_path, old, new):
    path = distribution(package).locate_file(relative_path)
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Unexpected {package} source in {relative_path}")
    path.write_text(source.replace(old, new))


replace(
    "chumpy",
    "chumpy/__init__.py",
    "from numpy import bool, int, float, complex, object, unicode, str, nan, inf",
    "from builtins import bool, int, float, complex, object, str\n"
    "from numpy import nan, inf\n\nunicode = str",
)
replace(
    "basicsr",
    "basicsr/data/degradations.py",
    "from torchvision.transforms.functional_tensor import rgb_to_grayscale",
    "from torchvision.transforms.functional import rgb_to_grayscale",
)
replace(
    "gfpgan",
    "gfpgan/utils.py",
    "os.path.join(ROOT_DIR, 'gfpgan/weights')",
    "os.environ.get('LHM_GFPGAN_WEIGHTS', os.path.join(ROOT_DIR, 'gfpgan/weights'))",
)
