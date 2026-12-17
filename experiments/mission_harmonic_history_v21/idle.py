import os, subprocess, time


def occupied():
    ids = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).split()
    return any(pid != str(os.getpid()) for pid in ids)


if __name__ == "__main__":
    while occupied():
        time.sleep(10)
