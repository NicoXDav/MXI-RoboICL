"""Frozen R execution bounds and RGB-only observation contract."""
import os

WORKSPACE = dict(x=(-.75,.75), y=(-.75,.60), z=(.74,1.45))
SETTLE_MAX_STEPS = int(os.environ.get('ROBOICL_POUR_SETTLE_MAX',10))
SETTLE_TOL_RAD = float(os.environ.get('ROBOICL_POUR_SETTLE_TOL',.01))


class BadRequest(Exception):
    pass


class NoDepth(dict):
    def __getitem__(self,key):
        raise KeyError('Depth is unavailable: use the current RGB images and camera calibration.')
