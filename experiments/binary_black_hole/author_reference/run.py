"""Build and execute the pinned authors' example in a fresh directory."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from compare import HERE, ROOT, compare

SHA = "3dbadbd5af50355a71378f2cb76053da61f453e66bb61696334ae394909b1f42"


def build(folder):
    package = ROOT / "output/bbh-hybrid/public_repo.zip"
    if hashlib.sha256(package.read_bytes()).hexdigest() != SHA:
        raise ValueError("Wrong archive")
    folder.mkdir(parents=True)
    with zipfile.ZipFile(package) as archive:
        for name in archive.namelist():
            if name.startswith("public_repo/"):
                archive.extract(name, folder)
    os.chdir(folder)
    windows = os.name == "nt"
    zig = ROOT / "runtime/bbh-reference/ziglang" / ("zig.exe" if windows else "zig")
    os.environ.update(TEMP=str(folder), TMP=str(folder), ZIG_GLOBAL_CACHE_DIR=str(folder.parent / "cache"))
    src = Path("public_repo/CBwaves/src")
    shutil.copytree(src.parent / "include", "include")
    Path("boost/algorithm").mkdir(parents=True)
    shutil.copy(HERE / "string.hpp", "boost/algorithm")
    for name in ("reference.c", "tensor.h"):
        shutil.copy(HERE / name, ".")
    rk = Path("include/RK4.h")
    rk.write_bytes(rk.read_bytes().replace(b"if(getComponentName(i+1) == name)",
                                           b"if(i+1 < getNumComponents() && getComponentName(i+1) == name)"))
    code = (src / "cbwaves.cxx").read_bytes().replace(b"*(ObserverParameters*)0", b"obs")
    if windows:
        code = code.replace(b"/dev/null", b"NUL")
    Path("cb.cxx").write_bytes(code)
    flags = ["-I.", "-O2", "-ffp-contract=off"]
    library = "reference.dll" if windows else "reference.so"
    binary = "cbwaves.exe" if windows else "cbwaves"
    subprocess.run([zig, "cc", *flags, "-shared", "-fPIC", "reference.c", "-o", library], check=True)
    subprocess.run([zig, "c++", "-std=c++14", *flags, "cb.cxx", src / "ConfigFile.cxx",
                    "-o", binary, "-DM_PI=3.141592653589793"], check=True)
    driver = (src / "driver_PN_run.py").read_text(encoding="utf8")
    driver = driver.replace("cbwbinary = find('cbwaves',path)", f"cbwbinary = os.path.abspath('{binary}')")
    driver = driver.replace("call([cbwbinary, inifile])", "subprocess.check_call([cbwbinary, inifile])")
    Path("driver.py").write_text("import numpy as np\nnp.random.seed(0)\n"+driver, encoding="utf8")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "runtime/bbh-reference/hdf"), str(src.resolve())])
    with open("run.log", "w") as log:
        subprocess.run([sys.executable, "driver.py"], stdout=log, stderr=subprocess.STDOUT, check=True)
    compare(folder)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
