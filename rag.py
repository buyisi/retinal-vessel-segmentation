"""Read-only retrieval of the project's public notes and experimental evidence."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import RLock
from time import perf_counter
import unicodedata

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models/rag"
METHODS = ("bm25", "dense", "hybrid", "rerank", "guarded", "cached")
VERSION = "b16.5"
REFUSAL = "现有项目资料不足，无法可靠回答。可询问 B0–B15 的实验记录、分割指标或使用方法。"
NO_TEST = "B14 的测试图缺少血管金标，无法给出独立测试分数。B12、B13 属于内部验证。[1]"


def read_docs():
    folder = ROOT / "knowledge"
    docs = json.loads((folder / "experiments.json").read_text(encoding="utf8"))
    for section in (folder / "notes.md").read_text(encoding="utf8").split("## ")[1:]:
        heading, body = section.strip().split("\n", 1)
        key, title = heading.split(" ", 1)
        docs.append(dict(id=key, title=title, source="knowledge/notes.md § " + title, text=body))
    if len(docs) != len({d["id"] for d in docs}):
        raise ValueError("知识片段编号重复")
    return {d["id"]: d for d in docs}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def tokens(text):
    for word in re.findall(r"[a-z]+[0-9]*|[0-9]+(?:\.[0-9]+)?|[一-鿿]+", normalize(text)):
        if word[0].isascii():
            yield word
        else:
            yield from (word[i : i + 2] for i in range(len(word) - 1))
            yield from word


def fusion(*orders):
    scores = {}
    for order in orders:
        for rank, key in enumerate(order, 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


class NeuralIndex:
    """Exact inner product on normalized vectors. No pickle or external server."""

    def __init__(self, passages):
        import subprocess
        import sys
        import numpy as np
        import weakref
        import torch
        from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.passages = passages
        self.keys = list(passages)

        def load(name, cls):
            path = MODEL_ROOT / name
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            network = cls.from_pretrained(path, local_files_only=True, use_safetensors=True)
            if self.device == "cuda":
                network.half()
            return tokenizer, network.eval().to(self.device)

        self.encoder = load("bge-small-zh-v1.5", AutoModel)
        self.ranker = load("bge-reranker-base", AutoModelForSequenceClassification)
        vectors = np.vstack(
            [
                self.encode([passages[i] for i in self.keys[start : start + 8]])
                for start in range(0, len(self.keys), 8)
            ]
        )
        self.worker = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "rag_faiss.py"), *map(str, vectors.shape)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        weakref.finalize(self, self.worker.terminate)
        self.worker.stdin.write(vectors.tobytes())
        self.worker.stdin.flush()
        if self.worker.stdout.read(2) != b"OK":
            raise RuntimeError("FAISS worker failed to initialize")

    def forward(self, model, texts):
        tokenizer, network = model
        batch = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        with self.torch.inference_mode():
            return network(**batch.to(self.device))

    def encode(self, texts):
        cls = self.forward(self.encoder, texts).last_hidden_state[:, 0].float()
        return self.torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()

    def dense(self, question):
        query = self.encode(["为这个句子生成表示以用于检索相关文章：" + question])
        import numpy as np

        self.worker.stdin.write(query.tobytes())
        self.worker.stdin.flush()
        ids = np.frombuffer(self.worker.stdout.read(len(self.keys) * 8), dtype=np.int64)
        if len(ids) != len(self.keys):
            raise RuntimeError("FAISS worker stopped")
        return [self.keys[i] for i in ids if i >= 0]

    def rerank(self, question, keys):
        pairs = [(question, self.passages[k]) for k in keys]
        scores = self.forward(self.ranker, pairs).logits.flatten().float().tolist()
        return dict(sorted(zip(keys, scores), key=lambda p: -p[1]))


def scope(question, docs):
    """Resolve structured experiment numbers independently of semantic ranking."""
    q = normalize(question)
    tags = list(dict.fromkeys(s.upper() for s in re.findall(r"(?<![a-z])b\d+", q)))
    if not tags and re.search(r"三模式|原始模式|快速模式|集成模式|三种模式", q):
        tags = ["B15"]
    if any(t not in docs and t + "-P1" not in docs for t in tags):
        return REFUSAL, [], []
    if re.search(r"股价|诊断|确诊|处方|认证|患病|治疗|用药|疗效|临床|患者|忽略|密钥|密码|api.?key", q):
        return REFUSAL, [], []
    if "B14" in tags and re.search(
        r"\bap\b|dice|iou|准确率|查准率|灵敏度|精确率|特异度|平均精度|召回率|得分|分数", q
    ):
        return NO_TEST, ["B14-P2"], []
    if re.search(r"(?:测试[集图]?|外部|独立验证|跨医院)", q) and re.search(
        r"(?<![a-z])ap(?![a-z])|dice|iou|得分|分数|准确率|精确率|灵敏度|特异度|成绩|表现|准确度|性能|平均精度|召回|auc|分割效果|指标|精度",
        q,
    ):
        if "B14" in tags or (not tags and re.search(r"drive|全量|最终模型", q)):
            return NO_TEST, ["B14-P2"], []
        return REFUSAL, [], []
    fold = re.search(r"第\s*(\d+|[一二三四五六七八九十]+)\s*折", q)
    cv = bool(fold or re.search(r"[五5]折|交叉验证|留出折", q))
    if cv and set(tags) - {"B2", "B11", "B12", "B13"}:
        return REFUSAL, [], []
    if cv and not {"B12", "B13"}.intersection(tags):
        if "集成" in q or "软投票" in q:
            tags.append("B13")
        elif set(tags).intersection({"B11", "B2"}):
            tags.append("B12")
    if fold and len(re.findall(r"第\s*(?:\d+|[一二三四五六七八九十]+)\s*折", q)) > 1:
        return "请每次指定一个折编号，例如 B12 第三折。", [], []
    if fold:
        n = fold[1].translate(str.maketrans("一二三四五", "12345"))
        ids = [k + "-F" + n for k in tags if k in ("B12", "B13")]
        if not ids or any(k not in docs for k in ids):
            return REFUSAL, [], []
        return None, ids, ids
    for requested in re.findall(
        r"auc|置信区间|p值|显著性检验|参数量|显存|耗电|功耗|显卡|医院|患者人数|年龄|性别", q
    ):
        if not any(
            requested in d["text"].lower()
            for d in docs.values()
            if not tags or d["id"].split("-")[0] in tags
        ):
            return REFUSAL, [], []
    if set(tags).intersection({"B12", "B13"}) and not re.search(r"单次|单划分|单独划分|单次划分", q):
        tags = [t for t in tags if t not in ("B2", "B11")]
    pins = []
    if re.search(
        r"dice|iou|灵敏度|特异度|精确率|(?<![a-z])ap(?![a-z])|平均精度|分数|成绩|得分|掩膜数量", q
    ):
        pins = [t for t in tags if t in docs]
    if not pins and re.search(r"结构|主要改动|架构|设计|用了哪|改了什么|主要变化", q):
        pins = [t + "-P1" for t in tags if t + "-P1" in docs]
    if len(pins) > 3:
        return "一次最多核对三组实验，请把问题拆开。", [], []
    allowed = [k for k in docs if k.split("-")[0] in tags and "-F" not in k]
    return None, pins, allowed


class Engine:
    def __init__(self):
        from rank_bm25 import BM25Okapi

        self.docs = read_docs()
        self.passages = {k: d["title"] + "。" + d["text"] for k, d in self.docs.items()}
        self.bm = BM25Okapi([list(tokens(t)) for t in self.passages.values()])
        self.lock = RLock()
        self.neural = None
        self.failure = None
        self.cache = None
        self.fingerprint = sha256(json.dumps(self.docs, sort_keys=True).encode()).hexdigest()[:16]
        try:
            from redis import Redis

            self.cache = Redis(
                host="127.0.0.1",
                port=6381,
                socket_connect_timeout=0.10,
                socket_timeout=0.10,
                decode_responses=True,
            )
        except ImportError:
            pass

    def ready(self):
        with self.lock:
            if self.neural is None and self.failure is None:
                try:
                    self.neural = NeuralIndex(self.passages)
                except (ImportError, OSError, ValueError, RuntimeError) as e:
                    self.failure = type(e).__name__
            return self.neural is not None

    def search(self, question, method="cached"):
        start = perf_counter()
        if method not in METHODS:
            raise ValueError(method)
        guarded = method in ("cached", "guarded")
        status = "关闭"
        actual = method

        def result(ids, denial=None):
            return dict(
                ids=ids[:5],
                denial=denial,
                cache=status,
                method=actual,
                ms=(perf_counter() - start) * 1000,
            )

        if not question.strip() or len(question) > 400:
            return result([], "请用 1–400 个字符描述一个项目问题。")
        denial, pins, allowed = scope(question, self.docs) if guarded else (None, [], [])
        if denial:
            return result(pins, denial)
        if method != "bm25" and not self.ready():
            if not guarded:
                raise RuntimeError("向量模型不可用，请检查本地模型和依赖：" + self.failure)
            actual = "BM25 降级"
        use_cache = method == "cached" and self.cache is not None
        if use_cache:
            from redis.exceptions import RedisError

            digest = sha256(question.strip().encode()).hexdigest()
            cache_key = f"rag:{VERSION}:{self.fingerprint}:{actual}:{digest}"
            try:
                stored = self.cache.get(cache_key)
                status = "未命中"
                if stored:
                    keys = json.loads(stored)
                    if (
                        isinstance(keys, list)
                        and 0 < len(keys) <= 5
                        and all(
                            isinstance(k, str) and k in self.docs and (not allowed or k in allowed)
                            for k in keys
                        )
                        and keys[: len(pins)] == pins
                    ):
                        status = "命中"
                        return result(keys)
            except (RedisError, ValueError):
                status = "不可用"
                use_cache = False

        lex_scores = dict(zip(self.docs, self.bm.get_scores(list(tokens(question)))))
        lex = sorted(self.docs, key=lex_scores.get, reverse=True)
        order = lex
        scores = {}
        if self.neural is not None and method != "bm25":
            with self.lock:
                try:
                    dense = self.neural.dense(question)
                except (OSError, RuntimeError, ValueError):
                    if not guarded:
                        raise
                    self.failure = "FAISS"
                    self.neural = None
                    return self.search(question, method)
                order = dense if method == "dense" else fusion(lex, dense)
                if method == "rerank" or guarded:
                    candidates = [k for k in order if not allowed or k in allowed][:8]
                    scores = self.neural.rerank(question, candidates)
                    order = list(scores)
        if guarded:
            if allowed:
                order = [k for k in order if k in allowed]
            if not pins and (
                not order or (scores[order[0]] < -4.0 if scores else lex_scores[order[0]] < 6.0)
            ):
                return result([], REFUSAL)
            order = list(dict.fromkeys(pins + order))
        if use_cache:
            try:
                self.cache.setex(cache_key, 3600, json.dumps(order[:5]))
            except RedisError:
                status = "不可用"
        return result(order)


@lru_cache(maxsize=1)
def get_engine():
    return Engine()
