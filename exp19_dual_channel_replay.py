"""Compatibility entry point for experiments/E19/code/exp19_dual_channel_replay.py."""
from pathlib import Path as _CompatibilityPath
_compatibility_source = _CompatibilityPath(__file__).resolve().parent / "experiments/E19/code/exp19_dual_channel_replay.py"
__file__ = str(_compatibility_source)
exec(compile(_compatibility_source.read_bytes(), __file__, "exec"), globals())
