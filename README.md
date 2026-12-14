# Minimum Vertex Cover: Fast Exact Graph Kernel

[![make.fun competition](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd.svg)](https://make.fun/competitions/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd)
[![rank](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd/hungndp/min-vertex-cover-exact-20261214/rank.svg)](https://make.fun/competitions/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd)
[![reward](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd/hungndp/min-vertex-cover-exact-20261214/reward.svg)](https://make.fun/competitions/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd)

Exact minimum vertex cover size for every graph in a batch (up to 64 graphs
of up to 40 vertices), entered in
[Minimum Vertex Cover: Fast Exact Graph Kernel](https://make.fun/competitions/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd)
on make.fun.

## Method

Minimum vertex cover = N − maximum independent set, and a maximum
independent set is a maximum clique in the complement graph. `main.py`
(stdlib only) runs a Tomita-style branch and bound on the complement with a
greedy-colouring upper bound over Python-int bitmasks, seeded by a greedy
clique. Around the core: isolated-vertex and leaf reductions,
connected-component splitting, a bipartite fast path (Kőnig: cover =
maximum matching, which also covers forests), and degree-ascending
relabelling on sparse irregular components to tighten the colouring bound.

## Run

Reads the only file in `/input` (`<id>.in`) and writes one answer per graph
to `/output/<id>.out`:

```sh
python3 -P -s main.py
```
