"""Descarga en paralelo por rangos (HF da ~0,8 MB/s por conexión). Reanudable: los
pedazos terminados quedan en <archivo>.parts. Uso: pdl.py URL DESTINO [conexiones]"""
import json
import os
import sys
import threading
import time
import urllib.request

CHUNK = 64 * 2**20


def head(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.geturl(), int(r.headers["Content-Length"])


def main(url, dest, n=24):
    final, size = head(url)
    parts_path = dest + ".parts"
    done = set(json.load(open(parts_path))) if os.path.exists(parts_path) else set()
    if not os.path.exists(dest) or os.path.getsize(dest) != size:
        with open(dest, "ab") as f:
            f.truncate(size)
    todo = [i for i in range((size + CHUNK - 1) // CHUNK) if i not in done]
    lock = threading.Lock()
    fd = os.open(dest, os.O_WRONLY)
    t0, got = time.time(), [0]
    nonlocal_final = [final]

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                i = todo.pop(0)
            a, b = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
            for attempt in range(30):
                try:
                    req = urllib.request.Request(nonlocal_final[0], headers={"Range": f"bytes={a}-{b}"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data = r.read()
                    if len(data) != b - a + 1:
                        raise IOError("corto")
                    os.pwrite(fd, data, a)
                    break
                except Exception:
                    time.sleep(3)
                    if attempt % 5 == 4:  # la URL firmada del CDN puede vencer
                        try:
                            nonlocal_final[0] = head(url)[0]
                        except Exception:
                            pass
            else:
                print("FALLÓ pedazo", i, flush=True)
                continue
            with lock:
                done.add(i)
                got[0] += b - a + 1
                json.dump(sorted(done), open(parts_path, "w"))

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(n)]
    for t in ths:
        t.start()
    total_chunks = (size + CHUNK - 1) // CHUNK
    while any(t.is_alive() for t in ths):
        time.sleep(15)
        el = time.time() - t0
        print(f"{os.path.basename(dest)}: {len(done)}/{total_chunks} pedazos · {got[0]/el/2**20:.1f} MB/s", flush=True)
    os.close(fd)
    if len(done) == total_chunks:
        os.remove(parts_path)
        print("OK", dest, flush=True)
    else:
        print("INCOMPLETO", dest, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
