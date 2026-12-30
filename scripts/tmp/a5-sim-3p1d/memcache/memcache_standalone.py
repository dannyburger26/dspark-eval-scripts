#!/usr/bin/env python3
"""Standalone MemCache LocalService provider for A3 (provides host DRAM pool)."""
import time

from memcache_hybrid import DistributedObjectStore


store = DistributedObjectStore()
result = store.init(0)
if result != 0:
    raise RuntimeError(f"Failed to initialize Memcache: {result}")
print("Successfully initialized Memcache", flush=True)

while True:
    time.sleep(1)
