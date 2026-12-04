"""Makes every test in a module run against THAT module's database and settings file.
pytest imports all test modules first and runs them afterwards, so module-level os.environ assignments would
otherwise be overwritten by whichever module was imported last."""
import functools
import os


def isolate(module_globals: dict) -> None:
    db, st = os.environ["BHARAT_DB"], os.environ["BHARAT_SETTINGS"]

    def wrap(fn):
        @functools.wraps(fn)
        def inner(*a, **k):
            os.environ["BHARAT_DB"], os.environ["BHARAT_SETTINGS"] = db, st
            return fn(*a, **k)
        return inner

    for name, obj in list(module_globals.items()):
        if name.startswith("test_") and callable(obj):
            module_globals[name] = wrap(obj)
