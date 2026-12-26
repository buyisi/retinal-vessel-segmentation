"""Small FAISS worker to isolate Windows OpenMP runtimes from PyTorch."""

import sys


def main(rows, dim):
    import numpy as np
    import faiss

    index = faiss.IndexFlatIP(dim)
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    docs = np.frombuffer(source.read(rows * dim * 4), dtype=np.float32).reshape(rows, dim)
    index.add(docs)
    sink.write(b"OK")
    sink.flush()
    while data := source.read(dim * 4):
        vector = np.frombuffer(data, dtype=np.float32).reshape(1, dim)
        _, indices = index.search(vector, rows)
        sink.write(indices.astype(np.int64).tobytes())
        sink.flush()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
