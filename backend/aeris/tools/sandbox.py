"""run_python sandbox (docs/15 §3). Best-effort isolation; NOT a security boundary unless backend=docker."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

GUARD = textwrap.dedent('''
    import builtins, sys
    _blocked = {"socket", "urllib", "urllib3", "requests", "httpx", "subprocess", "http", "ftplib", "smtplib",
                "asyncio.subprocess", "multiprocessing", "ctypes"}
    _orig_import = builtins.__import__
    def _guarded(name, *a, **k):
        root = name.split(".")[0]
        if name in _blocked or root in _blocked:
            raise ImportError(f"module {name!r} is blocked in the Aeris sandbox")
        return _orig_import(name, *a, **k)
    builtins.__import__ = _guarded
    import os
    os.system = lambda *a, **k: (_ for _ in ()).throw(PermissionError("os.system blocked"))
    os.popen = lambda *a, **k: (_ for _ in ()).throw(PermissionError("os.popen blocked"))
''')

RUNNER = textwrap.dedent('''
    import json, sys, traceback
    import pandas as pd
    inputs = {}
    for name in json.load(open("inputs.json")):
        inputs[name] = pd.read_parquet(name + ".parquet")
    df = next(iter(inputs.values())) if inputs else None
    ns = {"inputs": inputs, "df": df, "pd": pd}
    try:
        import numpy as np
        ns["np"] = np
        exec(compile(open("user_code.py").read(), "user_code.py", "exec"), ns)
        out = ns.get("output", ns.get("df"))
        if isinstance(out, pd.DataFrame):
            out.to_parquet("output.parquet")
        print("__ADS_OK__")
    except Exception:
        traceback.print_exc()
        sys.exit(3)
''')


def _limit_memory_windows(pid: int, mb: int) -> None:
    try:
        import win32api
        import win32con
        import win32job

        job = win32job.CreateJobObject(None, "")
        info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        info["ProcessMemoryLimit"] = mb * 1024 * 1024
        info["BasicLimitInformation"]["LimitFlags"] = (win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY |
                                                       win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS)
        info["BasicLimitInformation"]["ActiveProcessLimit"] = 1
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
        h = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid)
        win32job.AssignProcessToJobObject(job, h)
    except Exception:
        pass


def run_sandboxed(code: str, input_frames: dict, timeout_s: int = 60, memory_mb: int = 2048,
                  backend: str = "subprocess") -> dict:
    work = Path(tempfile.mkdtemp(prefix="aeris_sbx_"))
    try:
        names = []
        for name, df in input_frames.items():
            df.to_parquet(work / f"{name}.parquet")
            names.append(name)
        (work / "inputs.json").write_text(json.dumps(names), encoding="utf-8")
        (work / "user_code.py").write_text(code, encoding="utf-8")
        (work / "run.py").write_text(GUARD + RUNNER, encoding="utf-8")
        if backend == "docker":
            cmd = ["docker", "run", "--rm", "--network", "none", "--memory", f"{memory_mb}m", "--read-only",
                   "-v", f"{work}:/w", "-w", "/w", "--tmpfs", "/tmp", "python:3.12-slim",
                   "sh", "-c", "pip install -q pandas pyarrow numpy >/dev/null 2>&1; python -I run.py"]
        else:
            cmd = [sys.executable, "-I", "run.py"]
        proc = subprocess.Popen(cmd, cwd=str(work), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if sys.platform == "win32" and backend != "docker":
            _limit_memory_windows(proc.pid, memory_mb)
        elif backend != "docker":
            pass
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            return {"ok": False, "error": f"timeout after {timeout_s}s", "stdout": "", "stderr": ""}
        ok = proc.returncode == 0 and "__ADS_OK__" in out
        result = {"ok": ok, "stdout": out[-4000:], "stderr": err[-4000:], "returncode": proc.returncode}
        if ok and (work / "output.parquet").exists():
            import pandas as pd

            result["output"] = pd.read_parquet(work / "output.parquet")
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)
