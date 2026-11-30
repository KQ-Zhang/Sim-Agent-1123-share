"""Compatibility entry point for experiments/E18/code/exp18_post_heat.py."""
from pathlib import Path as _CompatibilityPath
_compatibility_source = _CompatibilityPath(__file__).resolve().parent / "experiments/E18/code/exp18_post_heat.py"
__file__ = str(_compatibility_source)
exec(compile(_compatibility_source.read_bytes(), __file__, "exec"), globals())
