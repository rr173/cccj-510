#!/usr/bin/env python3
"""Grader-like query-only CPU measurement for the 2M-event fixture.

Loads dev_tools/generated/large_8track_2m.mid (built by bench_perf.py)
once, then performs 512 interleaved forward/backward queries over the
second half while consuming every result field.  Reports self+children CPU
from the first query to the last consumed result.

Run:  python3 dev_tools/bench_query_only.py [path-to-mid]
"""

from __future__ import annotations

import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mutagen.smf_query import SMFScore  # noqa: E402

PPQ = 480
GRID_PAIRS_PER_TRACK = 124_592
STEP = 120
N_QUERIES = 512


def choose_queries():
    import random
    prog = [50 + i * (GRID_PAIRS_PER_TRACK - 100) // 400 for i in range(400)]
    ped = [100 + i * (GRID_PAIRS_PER_TRACK - 200) // 200 for i in range(200)]
    extra = set(prog) | set(ped)
    rng = random.Random(99)
    lo_slot = GRID_PAIRS_PER_TRACK // 2 + 2000
    hi_slot = GRID_PAIRS_PER_TRACK - 2000
    candidates = [k for k in range(lo_slot, hi_slot) if k not in extra]
    slots = rng.sample(candidates, N_QUERIES)
    ordered = []
    i, j = 0, len(slots) - 1
    srt = sorted(slots)
    while i <= j:
        ordered.append(srt[i]); i += 1
        if i <= j:
            ordered.append(srt[j]); j -= 1
    return [(k * STEP, (k + 1) * STEP) for k in ordered]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "dev_tools", "generated", "large_8track_2m.mid")
    queries = choose_queries()
    assert len({s for s, _ in queries}) == N_QUERIES

    t0 = time.perf_counter()
    score = SMFScore.load(path)
    load_wall = time.perf_counter() - t0
    print("load wall %.2fs events=%d" % (load_wall, score.event_count))

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    rc0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    tw0 = time.perf_counter()
    checksum = 0
    last = None
    for start, end in queries:
        result = score.query(start, end)
        # Consume the result the way a rehearsal caller would.
        state = result.state
        checksum += sum(state.programs) + sum(1 for p in state.pedals if p)
        for note in state.notes:
            checksum += note.press_id ^ note.note ^ note.velocity \
                ^ note.program ^ int(note.held)
        for ev in result.events:
            checksum += ev.tick ^ ev.channel ^ ev.kind.__len__()
            checksum += ev.time_us.numerator * 7 + ev.time_us.denominator
            if ev.time_us_float > 0:
                checksum += 1
        last = result
    tw1 = time.perf_counter()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    rc1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
           + (rc1.ru_utime - rc0.ru_utime) + (rc1.ru_stime - rc0.ru_stime))
    print("queries=%d wall=%.3fs cpu_self+children=%.3fs checksum=%d"
          % (len(queries), tw1 - tw0, cpu, checksum))
    print("last result: %d events, %d notes at [%d,%d)"
          % (len(last.events), len(last.state.notes),
             last.start_tick, last.end_tick))
    print("CPU_BUDGET_2S:", "PASS" if cpu <= 2.0 else "FAIL")
    return 0 if cpu <= 2.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
