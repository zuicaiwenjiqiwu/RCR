"""Rebuild the *raw* PN run from the verified Zenodo archive (Linux/GCC)."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHA = "3dbadbd5af50355a71378f2cb76053da61f453e66bb61696334ae394909b1f42"
M = 1476.62504  # input total geometric mass in metres
C = 299792458.


def build(work, dt=1.e-6):
    archive = ROOT / "output/bbh-hybrid/public_repo.zip"
    if sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected Zenodo 10841021 public_repo.zip")
    work = work.resolve()
    work.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        for entry in z.namelist():
            if entry.startswith(("public_repo/CBwaves/src/", "public_repo/CBwaves/include/")):
                z.extract(entry, work)
    src = work / "public_repo/CBwaves/src"
    shutil.copytree(src.parent / "include", work / "include")
    (work / "boost/algorithm").mkdir(parents=True)
    shutil.copy(HERE.parent / "author_reference/string.hpp", work / "boost/algorithm")
    # Match the reference experiment's two undefined-behaviour fixes.
    rk = work / "include/RK4.h"
    rk.write_bytes(rk.read_bytes().replace(b"if(getComponentName(i+1) == name)",
                                          b"if(i+1 < getNumComponents() && getComponentName(i+1) == name)"))
    (work / "cb.cxx").write_bytes((src / "cbwaves.cxx").read_bytes().replace(b"*(ObserverParameters*)0", b"obs"))
    subprocess.run(["g++", "-std=c++14", "-O2", "-include", "cstring", "-include", "algorithm", "-ffp-contract=off", "-I.", "cb.cxx",
                    str(src / "ConfigFile.cxx"), "-o", "cbwaves"], cwd=work, check=True)
    driver = (src / "driver_PN_run.py").read_text()
    # Stop at the raw output: do not use the author's artificial merger.
    driver = driver.split("#! Gives the configuration")[0]
    driver = driver.replace("import h5py", "").replace("from trajectory_tools import *", "")
    for old, new in [("M1 = (0.5)", "M1 = 36/65"), ("M2 = (0.5)", "M2 = 29/65"),
                     ("s1z = 0.9", "s1z = 0.31"), ("s2z = 0.9", "s2z = -0.46"),
                     ("r0 = 40.0", "r0 = 12.0"), ("dt = 10000 / 1e10", f"dt = {dt}"),
                     ("tmax = 3.0e20 / 1e10", "tmax = 0.02"),
                     ("CircularOrbit_a9_m05_sep40", "aligned12")]:
        if old not in driver:
            raise ValueError(old)
        driver = driver.replace(old, new)
    (work / "driver.py").write_text(driver)
    with (work / "run.log").open("w") as log:
        for cmd in ([sys.executable, "driver.py"], ["./cbwaves", "aligned12.ini"]):
            subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    raw = work / "aligned12.dat"
    a = np.loadtxt(raw)
    if a.shape[1] != 16 or not np.isfinite(a).all() or not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError("Invalid CBwaves time series")
    np.savez_compressed(work / "cb.npz", time=a[:, 0]*C/M, pos=a[:, 1:7].reshape(-1, 2, 3)/M,
                        chi=a[:, 7:13].reshape(-1, 2, 3), source=SHA, dt=dt,
                        raw_sha256=sha256(raw.read_bytes()).hexdigest())


if __name__ == "__main__":
    build(Path(sys.argv[1]), *map(float, sys.argv[2:]))
