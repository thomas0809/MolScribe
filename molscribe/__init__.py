import os

# albumentations >= 1.4 checks PyPI for a newer version on import (a network call on every start): off by default here
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from .interface import MolScribe  # noqa: E402
