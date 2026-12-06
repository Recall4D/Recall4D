"""Backbones Recall4D runs on.  An adapter is imported when its backbone is built, because it needs that
backbone's own repository to be installed."""
import importlib
import os
import sys

# name -> (adapter module, class, kind of adapter, repository, package folder inside the repository)
ADAPTERS = {
    "point4d": ("recall4d.backbones.point4d", "Point4D", "query", "https://github.com/point-4d/Point4D", "point4d"),
    "4rc": ("recall4d.backbones.fourrc", "FourRC", "dense", "https://github.com/Luo-Yihang/4RC", "arc"),
}
KIND = {name: adapter[2] for name, adapter in ADAPTERS.items()}


def build(name, repo=None, **kw):
    """Build a backbone by name.  repo: path of the backbone's repository if it is not pip-installed."""
    name = name.lower()
    if name not in ADAPTERS:
        raise ValueError(f"unknown backbone {name!r} (available: {', '.join(ADAPTERS)}); "
                         "see docs/ADD_BACKBONE.md to add one")
    module, cls, _, url, package = ADAPTERS[name]
    if repo:
        repo = os.path.abspath(repo)
        if not os.path.isdir(os.path.join(repo, package)):
            raise SystemExit(f"repo must be the repository of {name} (no {package}/ in {repo!r})")
        if repo not in sys.path:
            sys.path.insert(0, repo)
    try:
        adapter = importlib.import_module(module)
    except ImportError as e:
        folder = url.rsplit("/", 1)[1]
        raise SystemExit(f"cannot import the {name} backbone [{e}].  If it is not installed: "
                         f"git clone {url} && pip install -e {folder}  (or pass repo=<its path>)")
    return getattr(adapter, cls)(**kw)
