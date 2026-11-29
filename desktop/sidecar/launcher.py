"""Tauri sidecar `aeris-server`: starts the bundled engine (aeris-engine/aeris-engine.exe next to this exe) inside a Windows
Job Object with KILL_ON_JOB_CLOSE, so the engine and its worker processes die together with the launcher.

The launcher is a PyInstaller onefile (bootloader parent + Python child). Tauri can only kill the bootloader, so the
child watches its parent processes (the bootloader and the desktop app, `AERIS_PARENT_PID`) and exits as soon as either
disappears; closing the job then kills the engine. This also covers a desktop-app crash.
"""
import os
import subprocess
import sys
import threading
import time


def engine_path() -> str:
    here = os.path.dirname(os.path.abspath(sys.executable))
    for cand in (os.path.join(here, "aeris-engine", "aeris-engine.exe"),
                 os.path.join(here, "resources", "aeris-engine", "aeris-engine.exe"),
                 os.path.join(here, "..", "aeris-engine", "aeris-engine.exe")):
        if os.path.exists(cand):
            return cand
    sys.stderr.write(f"aeris-engine not found next to {here}\n")
    sys.exit(2)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    if sys.platform == "win32":
        import ctypes

        SYNCHRONIZE = 0x00100000
        h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if not h:
            return False
        try:
            return ctypes.windll.kernel32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT -> still running
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _watch_parents(proc: subprocess.Popen) -> None:
    watched = [os.getppid()]
    try:
        watched.append(int(os.environ.get("AERIS_PARENT_PID", "0")))
    except ValueError:
        pass
    while proc.poll() is None:
        if not all(_pid_alive(p) for p in watched):
            try:
                proc.terminate()
            finally:
                os._exit(0)  # closing our job handle kills the engine tree
        time.sleep(1.0)


def main() -> int:
    proc = subprocess.Popen([engine_path(), *sys.argv[1:]])
    if sys.platform == "win32":
        try:
            import win32api
            import win32con
            import win32job

            job = win32job.CreateJobObject(None, "")
            info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
            info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
            h = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, proc.pid)
            win32job.AssignProcessToJobObject(job, h)
            globals()["_job"] = job  # keep the handle alive for the launcher's lifetime
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"job object setup failed: {e}\n")
    threading.Thread(target=_watch_parents, args=(proc,), daemon=True).start()
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 130


if __name__ == "__main__":
    sys.exit(main())
