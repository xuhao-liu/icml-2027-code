"""GMR (General Motion Retargeting, YanjieZe/GMR) IK, loaded without its package __init__ (which pulls in
viewer dependencies). Requires mink/qpsolvers/daqp/rich from configs/paths.toml python.gmr_site."""
from __future__ import annotations

import sys
import types

from borderline.paths import GMR_ROOT, GMR_SITE


def retargeter_class():
    if GMR_SITE not in sys.path:
        sys.path.append(GMR_SITE)
    name = "general_motion_retargeting"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(GMR_ROOT / name)]
        sys.modules[name] = pkg
    from general_motion_retargeting.motion_retarget import GeneralMotionRetargeting

    return GeneralMotionRetargeting