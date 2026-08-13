"""Independent analysis stages for multi-seed experiments.

Analysis modules are loaded lazily so importing one stage does not pull in
unrelated experiment pipelines and their optional dependencies.
"""

__all__ = ["normalize", "metrics", "summary", "ensemble"]


def __getattr__(name: str):
    if name in __all__:
        from . import multiple_seeds
        return getattr(multiple_seeds, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
