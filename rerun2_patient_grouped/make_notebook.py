"""Build xcd_dental_grouped.ipynb (Kaggle, GPU T4 x2) from xcd_dental_grouped.py. Run: python make_notebook.py"""
import os, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
script = open(os.path.join(HERE, "xcd_dental_grouped.py"), encoding="utf-8").read()
nb = nbf.v4.new_notebook(); C = nb.cells
C.append(nbf.v4.new_markdown_cell("""# Paper 11 rerun 2 (patient-grouped folds): imbalance-aware YOLO26 on panoramic radiographs

Pre-specified design: `DESIGN_GROUPED.md`. **Settings:** Accelerator **GPU T4 x2**, Internet **On**, dataset
**nirmalgaud/dental-opg-x-ray-dataset-updated** added. Run all cells (Save Version → Save & Run All).

45 training runs are split over the two GPUs (about 1.5 h). If the session stops early, attach this notebook's
output as an input dataset and run again: finished runs are copied and skipped."""))
C.append(nbf.v4.new_code_cell("!pip install -q ultralytics==8.4.234\nimport ultralytics; print(ultralytics.__version__)"))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/xcd_dental_grouped.py\n" + script))
C.append(nbf.v4.new_code_cell("""import os, sys, time, subprocess
os.chdir("/kaggle/working")
os.environ["XCD_T0"] = str(time.time())          # the time guard counts from here
SCRIPT = "/kaggle/working/xcd_dental_grouped.py"
subprocess.run([sys.executable, SCRIPT, "--prepare"], check=True)
print(open("/kaggle/working/results/dataset_summary.json").read())"""))
C.append(nbf.v4.new_markdown_cell("Check the class crops: each row should show one pathology. Names were confirmed against the dataset's classification folders."))
C.append(nbf.v4.new_code_cell("""from IPython.display import Image, display
display(Image("/kaggle/working/results/class_examples.png"))"""))
C.append(nbf.v4.new_code_cell("""import torch, glob, json
n = max(1, torch.cuda.device_count())
print("GPUs:", torch.cuda.device_count())
if torch.cuda.device_count() < 2: print("WARNING: fewer than 2 GPUs - this will take about twice as long.")
procs = []
for k in range(n):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k) if torch.cuda.device_count() else "")
    procs.append(subprocess.Popen([sys.executable, SCRIPT, "--worker", str(k), "--nworkers", str(n)], env=env,
                                  stdout=open(f"/kaggle/working/results/stdout_g{k}.txt", "w"), stderr=subprocess.STDOUT))
jobs = json.load(open("/kaggle/working/results/jobs.json"))
while any(p.poll() is None for p in procs):
    time.sleep(300)
    done = len(glob.glob("/kaggle/working/results/runs/*/metrics.json"))
    print(time.strftime("%H:%M"), f"{done}/{len(jobs)} runs done", flush=True)
for k in range(n):
    print(f"--- worker {k} log (last lines) ---"); print("".join(open(f"/kaggle/working/results/log_g{k}.txt").readlines()[-8:]))"""))
C.append(nbf.v4.new_code_cell("""subprocess.run([sys.executable, SCRIPT, "--analyse"], check=True)
from IPython.display import Markdown
display(Markdown(open("/kaggle/working/results/SUMMARY.md").read()))"""))
C.append(nbf.v4.new_code_cell("""import shutil
shutil.rmtree("/kaggle/working/work", ignore_errors=True)   # keep the output small: only results/ is needed
shutil.make_archive("/kaggle/working/results_paper11_grouped", "zip", "/kaggle/working/results")
print("Download results_paper11_grouped.zip (or the results/ folder) from the Output tab.")"""))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
nbf.write(nb, os.path.join(HERE, "xcd_dental_grouped.ipynb"))
print("wrote xcd_dental_grouped.ipynb with", len(C), "cells")
