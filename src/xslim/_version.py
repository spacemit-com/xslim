"""One version source for the CLI, the Python package and legacy exports."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _get_version():
    module = Path(__file__).resolve()
    if module.parents[1].name == "src":
        path = module.parents[2] / "VERSION_NUMBER"
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    try:
        return version("xslim")
    except PackageNotFoundError:
        return "unknown"


__version__ = _get_version()
