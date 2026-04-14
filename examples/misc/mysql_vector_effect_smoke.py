import json
import os
import time

import pymysql

from mem0 import Memory
from mem0.configs.base import MemoryConfig


def ensure_database(host: str, port: int, user: str, password: str, database: str) -> None:
    conn = pymysql.connect(host=host, port=port, user=user, password=password, charset="utf8mb4", autocommit=True)
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{database}`")
    finally:
        conn.close()


def build_memory() -> Memory:
    host = os.getenv("MEM0_MYSQL_HOST", "127.0.0.1")
    port = int(os.getenv("MEM0_MYSQL_PORT", "3306"))
    user = os.getenv("MEM0_MYSQL_USER", "root")
    password = os.getenv("MEM0_MYSQL_PASSWORD", "")
    database = os.getenv("MEM0_MYSQL_DATABASE", "mem0_mysql_vector_smoke")
    collection_name = os.getenv("MEM0_MYSQL_COLLECTION", "memories")
    embedder_model = os.getenv("MEM0_EMBEDDER_MODEL", "all-MiniLM-L6-v2")

    ensure_database(host, port, user, password, database)

    config = MemoryConfig(
        llm={
            "provider": "mock",
            "config": {
                "model": "mock",
            },
        },
        embedder={
            "provider": "huggingface",
            "config": {
                "model": embedder_model,
            },
        },
        vector_store={
            "provider": "mysql_vector",
            "config": {
                "host": host,
                "port": port,
                "user": user,
                "password": password,
                "database": database,
                "collection_name": collection_name,
                "embedding_model_dims": 384,
                "metric": "cosine",
                "index_provider": "HNSWLIB",
                "index_mode": "MEMORY",
                "index_m": 16,
                "ssl_disabled": True,
            },
        },
    )
    return Memory(config)


def run_smoke() -> dict:
    memory = build_memory()
    user_id = "mem0-mysql-smoke-user"

    seed_memories = [
        "I am allergic to peanuts and tree nuts.",
        "I always prefer aisle seats on long flights.",
        "My dog's name is Pixel and he hates rain.",
        "I drink black coffee without sugar every morning.",
    ]
    queries = [
        {"query": "What food should I avoid?", "expected": "peanuts"},
        {"query": "Which airplane seat do I like?", "expected": "aisle"},
        {"query": "What is my dog's name?", "expected": "Pixel"},
        {"query": "How do I drink coffee?", "expected": "black coffee"},
    ]

    memory.reset()

    add_latency = []
    for text in seed_memories:
        started = time.perf_counter()
        memory.add(text, user_id=user_id, infer=False)
        add_latency.append(time.perf_counter() - started)

    results = []
    for item in queries:
        started = time.perf_counter()
        found = memory.search(item["query"], filters={"user_id": user_id}, top_k=3)
        latency = time.perf_counter() - started
        hit = any(item["expected"].lower() in entry["memory"].lower() for entry in found["results"])
        results.append(
            {
                "query": item["query"],
                "expected": item["expected"],
                "hit": hit,
                "latency_seconds": latency,
                "results": found["results"],
            }
        )

    hit_rate = sum(1 for item in results if item["hit"]) / len(results)
    summary = {
        "add_count": len(seed_memories),
        "avg_add_latency_seconds": sum(add_latency) / len(add_latency),
        "queries": results,
        "hit_rate": hit_rate,
    }

    print(json.dumps(summary, indent=2))

    if hit_rate < 1.0:
        raise SystemExit("Smoke failed: not all expected memories were retrieved")

    return summary


if __name__ == "__main__":
    run_smoke()
