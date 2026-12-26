"""Download only tokenizer metadata and safetensors, verifying ModelScope checksums."""

from pathlib import Path
import hashlib
import requests
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
FILES = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
    "vocab.txt",
    "sentencepiece.bpe.model",
}


def download(job):
    repo, entry = job
    name = entry["Path"]
    output = ROOT / "models/rag" / repo / name
    output.parent.mkdir(exist_ok=True, parents=True)
    expected = entry["Sha256"]
    if output.exists():
        with output.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == expected:
                return
    url = f"https://modelscope.cn/models/BAAI/{repo}/resolve/master/{name}"
    tmp = output.with_suffix(output.suffix + ".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=90) as response:
        response.raise_for_status()
        with tmp.open("wb") as f:
            for block in response.iter_content(1024 * 1024):
                f.write(block)
                digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {name}")
    tmp.replace(output)
    print(repo, name, output.stat().st_size, flush=True)


if __name__ == "__main__":
    jobs = []
    for repo in ["bge-small-zh-v1.5", "bge-reranker-base"]:
        url = (
            f"https://modelscope.cn/api/v1/models/BAAI/{repo}/repo/files?Revision=master&Recursive=true"
        )
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        jobs.extend(
            (repo, entry) for entry in response.json()["Data"]["Files"] if entry["Path"] in FILES
        )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, jobs))
