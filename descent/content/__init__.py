import importlib, pkgutil
for m in sorted(x.name for x in pkgutil.iter_modules(__path__) if x.name.startswith("w")):
    importlib.import_module(f"{__name__}.{m}")
