"""A Hugging Face repo (or some of its files) into a folder: large files in ranges over several connections, each
checked against the hub's sha256, resumable (a finished file is skipped). Anonymous; nothing is executed.

    python hf_get.py REPO DEST [--only GLOB ...] [--list]
"""
import argparse
import fnmatch
import hashlib
import os
import queue
import sys
import threading
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_url

CHUNK, PARTS = 16 << 20, 12


def big(url, path, size, sha):
    todo = queue.Queue()
    for lo in range(0, size, CHUNK):
        todo.put((lo, min(size, lo + CHUNK)))
    fd = os.open(path + ".part", os.O_RDWR | os.O_CREAT)
    os.ftruncate(fd, size)
    errors, done = [0], [0]

    def worker():
        while True:
            try:
                lo, hi = todo.get_nowait()
            except queue.Empty:
                return
            got = 0
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi - 1}", "User-Agent": "hf-get"})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=30) as r:
                    while lo + got < hi:
                        buf = r.read(min(1 << 18, hi - lo - got))
                        if not buf:
                            break
                        os.pwrite(fd, buf, lo + got)
                        got += len(buf)
                        done[0] += len(buf)
                        if time.time() - t0 > 8 and got / (time.time() - t0) < 4e5:
                            break
            except Exception:  # noqa: BLE001
                errors[0] += 1
                time.sleep(min(30, 1 + errors[0] // 8))
            if lo + got < hi:
                todo.put((lo + got, hi))
            if errors[0] > 3000:
                return

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(PARTS)]
    t0 = time.time()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(30)
        print(f"  {os.path.basename(path)}: {done[0] / 1e9:.2f} of {size / 1e9:.2f} GB, {done[0] / 1e6 / (time.time() - t0):.1f} MB/s",
              flush=True)
    os.close(fd)
    if not todo.empty():
        raise SystemExit(f"could not download {path}")
    h = hashlib.sha256()
    with open(path + ".part", "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != sha:
        os.remove(path + ".part")
        raise SystemExit(f"{path}: sha256 does not match the hub's")
    os.rename(path + ".part", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("dest")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    info = HfApi().model_info(a.repo, files_metadata=True)
    files = [s for s in info.siblings if (not a.only or any(fnmatch.fnmatch(s.rfilename, g) for g in a.only))
             and not any(fnmatch.fnmatch(s.rfilename, g) for g in a.skip)]
    total = sum(s.size or 0 for s in files)
    print(f"{a.repo} @ {info.sha}: {len(files)} files, {total / 1e9:.2f} GB", flush=True)
    if a.list:
        for s in files:
            print(f"  {(s.size or 0) / 1e9:8.3f} GB  {s.rfilename}")
        return
    os.makedirs(a.dest, exist_ok=True)
    open(os.path.join(a.dest, ".source"), "w").write(f"{a.repo} {info.sha}\n")
    for s in files:
        path = os.path.join(a.dest, s.rfilename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) == (s.size or 0):
            continue
        url = hf_hub_url(a.repo, s.rfilename, revision=info.sha)
        if s.lfs is not None and (s.size or 0) > CHUNK:
            sha = s.lfs.sha256 if hasattr(s.lfs, "sha256") else s.lfs["sha256"]
            big(url, path, s.size, sha)
        else:
            for attempt in range(8):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "hf-get"}), timeout=60) as r:
                        data = r.read()
                    open(path, "wb").write(data)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  {s.rfilename}: {e!r}; retry", flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                raise SystemExit(f"could not download {s.rfilename}")
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
