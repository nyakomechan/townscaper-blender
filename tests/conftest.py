"""Put the add-on root on ``sys.path`` so tests can ``import core.*``.

The package ``__init__.py`` at the repo root imports ``bpy`` and is therefore
unimportable outside Blender.  Tests deliberately import the ``core``
subpackage directly instead of the add-on package, which keeps the whole core
test suite runnable on a bare Python install.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
