"""Frozen entry point of the Aeris engine (PyInstaller onedir): `aeris-engine serve --port N`."""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    from aeris.cli.main import app

    sys.exit(app())
