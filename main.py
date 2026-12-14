"""Exact minimum vertex cover size for batches of graphs (N <= 40).

Reads the only file in /input (<id>.in), writes one answer per graph to
/output/<id>.out.  Standard library only.

Method: minimum vertex cover = N - maximum independent set, and a maximum
independent set is a maximum clique in the complement graph.  The core is a
Tomita-style branch and bound on the complement with a greedy-colouring
upper bound, over Python-int bitmasks.  Around it: isolated-vertex and
leaf reductions, connected-component splitting, and a bipartite fast path
(Koenig: cover = maximum matching) that also covers forests.
"""

import os


def _components(adj, mask):
    """Connected components of the induced subgraph, each as
    (component_mask, bipartition_or_None) from a single layered BFS:
    an edge inside one colour class proves the component non-bipartite."""
    comps = []
    rest = mask
    while rest:
        seed = rest & -rest
        colour = [seed, 0]
        comp = seed
        frontier = seed
        side = 0
        bipartite = True
        while frontier:
            nb = 0
            fr = frontier
            while fr:
                b = fr & -fr
                nb |= adj[b.bit_length() - 1]
                fr ^= b
            if nb & colour[side]:
                bipartite = False
            frontier = nb & rest & ~comp
            colour[side ^ 1] |= frontier
            comp |= frontier
            side ^= 1
        comps.append((comp, (colour[0], colour[1]) if bipartite else None))
        rest &= ~comp
    return comps


def _matching_size(adj, left, right):
    """Maximum bipartite matching (Kuhn), augmenting from the smaller side."""
    if left.bit_count() > right.bit_count():
        left, right = right, left
    nbrs = {}
    verts = []
    m = left
    while m:
        b = m & -m
        v = b.bit_length() - 1
        m ^= b
        lst = []
        nb = adj[v] & right
        while nb:
            b2 = nb & -nb
            lst.append(b2.bit_length() - 1)
            nb ^= b2
        nbrs[v] = lst
        verts.append(v)
    verts.sort(key=lambda v: len(nbrs[v]))
    match_r = {}  # right vertex -> left vertex
    seen = set()

    def augment(v):
        for u in nbrs[v]:
            if u in seen:
                continue
            seen.add(u)
            if u not in match_r or augment(match_r[u]):
                match_r[u] = v
                return True
        return False

    size = 0
    for v in verts:
        seen.clear()
        if augment(v):
            size += 1
    return size


def _max_clique(comp, k):
    """Maximum clique size in a k-vertex graph given by adjacency masks."""
    full = (1 << k) - 1
    # non[v]: the non-neighbours of v (excluding v); a colour class
    # keeps only these after taking v.
    non = [full ^ comp[v] ^ (1 << v) for v in range(k)]
    best = 0

    def expand(rsize, cand):
        nonlocal best
        # Greedy colouring of cand, packed as v | colour << 6 with colours
        # non-decreasing, so rsize + colour bounds any clique reachable
        # through that vertex or earlier ones.
        packed = []
        append = packed.append
        colour = 0
        p = cand
        while p:
            colour += 1
            base = colour << 6
            avail = p
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                append(v | base)
                p &= ~b
                avail &= non[v]
        for i in range(len(packed) - 1, -1, -1):
            code = packed[i]
            if rsize + (code >> 6) <= best:
                return
            v = code & 63
            new_cand = cand & comp[v]
            if new_cand:
                expand(rsize + 1, new_cand)
            elif rsize + 1 > best:
                best = rsize + 1
            cand &= ~(1 << v)

    if k:
        # Cheap greedy clique first, so the colouring bound prunes from
        # the very first branch: scan vertices, keep each one that is
        # adjacent to everything kept so far.
        cand = full
        greedy = 0
        order = sorted(range(k), key=lambda v: -comp[v].bit_count())
        for v in order:
            if (cand >> v) & 1:
                greedy += 1
                cand &= comp[v]
                if not cand:
                    break
        best = greedy
        expand(0, full)
    return best


def _solve_component(adj, mask, bip):
    """Minimum vertex cover of one connected induced subgraph (min deg >= 2
    unless it is a single vertex, which the caller has already removed)."""
    if bip is not None:
        return _matching_size(adj, bip[0], bip[1])
    verts = []
    degs = []
    m = mask
    while m:
        b = m & -m
        v = b.bit_length() - 1
        verts.append(v)
        degs.append((adj[v] & mask).bit_count())
        m ^= b
    k = len(verts)
    full = (1 << k) - 1
    # Colouring the complement picks low indices first, so putting the
    # lowest-degree vertices of this graph first (highest degree in the
    # complement) tightens the bound on sparse, irregular graphs.  On
    # dense or regular graphs it only costs the relabelling, so skip it.
    if sum(degs) <= 13 * k and min(degs) < max(degs):
        verts = [v for _, v in sorted(zip(degs, verts))]
    if verts == list(range(k)):
        comp = [full & ~adj[v] & ~(1 << v) for v in range(k)]
    else:
        pos = {v: i for i, v in enumerate(verts)}
        comp = []
        for i, v in enumerate(verts):
            nb = adj[v] & mask
            mapped = 0
            while nb:
                b = nb & -nb
                mapped |= 1 << pos[b.bit_length() - 1]
                nb ^= b
            comp.append(full & ~mapped & ~(1 << i))
    return k - _max_clique(comp, k)


def solve_graph(n, adj):
    """Exact minimum vertex cover size of the graph with adjacency masks."""
    mask = (1 << n) - 1
    cover = 0
    # Reductions: isolated vertices are never needed; for a leaf edge
    # (leaf, u) some minimum cover contains u, so take u and drop both.
    # Most hard graphs have minimum degree >= 2 and skip this entirely.
    if n and min(adj[v].bit_count() for v in range(n)) <= 1:
        mask, cover = _reduce(adj, mask)
    if not mask:
        return cover
    for comp_mask, bip in _components(adj, mask):
        cover += _solve_component(adj, comp_mask, bip)
    return cover


def _reduce(adj, mask):
    cover = 0
    while mask:
        iso = 0
        leaf_nb = 0
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            nb = adj[v] & mask
            if not nb:
                iso |= b
            elif not (nb & (nb - 1)):  # degree 1
                leaf_nb = b | nb
                break
        if iso:
            mask &= ~iso
        elif leaf_nb:
            cover += 1
            mask &= ~leaf_nb
        else:
            break
    return mask, cover


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        return  # no input mounted (run gate): exit quietly
    inputs = sorted(name for name in names if name.endswith(".in"))
    if not inputs:
        inputs = sorted(names)
    if not inputs:
        return
    name = inputs[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    answers = []
    bits = [1 << i for i in range(40)]
    if nums:
        idx = 1
        for _ in range(nums[0]):
            n = nums[idx]
            m = nums[idx + 1]
            idx += 2
            adj = [0] * n
            for _ in range(m):
                u = nums[idx]
                v = nums[idx + 1]
                idx += 2
                adj[u] |= bits[v]
                adj[v] |= bits[u]
            answers.append(str(solve_graph(n, adj)))
    out_name = (name[:-3] if name.endswith(".in") else name) + ".out"
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + out_name, "w") as fh:
        if answers:
            fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
