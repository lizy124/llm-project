import glob
import time

from torch_npu.profiler.profiler import analyse

dirs = sorted(glob.glob("/home/dsv41-pd/profile_runs/20261207_qwen38_27/raw/rank*_ascend_pt"))
print("dirs:", len(dirs), flush=True)
for d in dirs:
    t0 = time.time()
    print("START", d, flush=True)
    try:
        analyse(d)
        print("DONE", d, round(time.time() - t0, 1), flush=True)
    except Exception as e:
        print("FAIL", d, repr(e), flush=True)
print("PARSE_ALL_DONE", flush=True)
