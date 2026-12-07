"""Kaggle runner: clone the repo, build for sm_75, run the workbench."""
import os
import subprocess

REPO = "https://github.com/celikfana-lab/t4miku"
DST = "/kaggle/working/t4miku"

if not os.path.isdir(os.path.join(DST, "kernels")):
    subprocess.run(["git", "clone", "--depth", "1", REPO, DST], check=True)

os.chdir(DST)
subprocess.run(["bash", "tools/build_nvcc.sh", "sm_75"], check=True)
os.environ["T4_CUBINS"] = os.path.join(DST, "build")

src = open("tests/workbench.py", encoding="utf-8").read()
exec(compile(src, "tests/workbench.py", "exec"),
     {"__name__": "__main__", "__file__": os.path.join(DST, "tests/workbench.py")})
