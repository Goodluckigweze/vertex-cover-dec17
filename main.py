import os
from os import listdir, environ
from sys import setrecursionlimit
setrecursionlimit(10000)

def mis_component(adj, comp):
    # exact maximum independent set size of the induced subgraph on comp (bitmask)
    verts = []
    m = comp
    while m:
        l = m & -m; verts.append(l.bit_length() - 1); m ^= l
    best = 0
    order = sorted(verts, key=lambda v: (adj[v] & comp).bit_count())
    for seq in (order, order[::-1]):
        taken = 0; cnt = 0
        for v in seq:
            if not (taken >> v) & 1:
                cnt += 1; taken |= adj[v] | (1 << v)
        if cnt > best: best = cnt

    k = len(verts)
    if k > 1:
        deg2 = 0
        for v in verts: deg2 += (adj[v] & comp).bit_count()
        if deg2 * 100 >= 35 * k * (k - 1):
            # dense component: a maximum independent set here is a maximum
            # clique of the complement; pivoting Bron-Kerbosch on the
            # complement, seeded with the greedy incumbent above.
            cadj = [0] * len(adj)
            for v in verts: cadj[v] = comp & ~adj[v] & ~(1 << v)
            def bk(r, P):
                nonlocal best
                if not P:
                    if r > best: best = r
                    return
                if r + P.bit_count() <= best: return
                # pivot: vertex of P with most complement-neighbours in P
                u = -1; ud = -1; m = P
                while m:
                    l = m & -m; v = l.bit_length() - 1; m ^= l
                    d = (cadj[v] & P).bit_count()
                    if d > ud: ud = d; u = v
                cand = P & ~cadj[u]
                while cand:
                    l = cand & -cand; v = l.bit_length() - 1; cand ^= l
                    bk(r + 1, P & cadj[v])
                    P ^= l
                    if r + P.bit_count() <= best: return
            bk(0, comp)
            return best

    def bound_ok(mask, cur):
        # greedy clique cover: an independent set takes at most one vertex
        # per clique, so #cliques bounds what is still achievable.
        limit = best - cur
        mm = mask; cliques = 0
        while mm:
            cliques += 1
            if cliques > limit: return True
            l = mm & -mm; v = l.bit_length() - 1
            cand = adj[v] & mm; mm ^= l
            while cand:
                l2 = cand & -cand; u = l2.bit_length() - 1
                mm ^= l2; cand &= adj[u] & mm
        return cliques > limit

    def rec(mask, cur):
        nonlocal best
        while True:
            if not mask:
                if cur > best: best = cur
                return
            if cur + mask.bit_count() <= best:
                return
            # one scan: lowest-degree vertex (reductions) + highest (branch)
            m = mask; bv = -1; bd = -1; bnb = 0; lv = -1; ld = 99; lnb = 0
            while m:
                l = m & -m; v = l.bit_length() - 1; m ^= l
                nb = adj[v] & mask; d = nb.bit_count()
                if d < ld: ld = d; lv = v; lnb = nb
                if d > bd: bd = d; bv = v; bnb = nb
            if ld <= 1:
                # isolated vertex, or leaf: some optimum contains lv
                cur += 1; mask &= ~((1 << lv) | lnb); continue
            if ld == 2:
                a = lnb & -lnb; b = lnb ^ a
                if adj[a.bit_length() - 1] & b:
                    # triangle: some optimum contains lv
                    cur += 1; mask &= ~((1 << lv) | lnb); continue
                # neighbours not adjacent: some optimum contains lv, or both
                # neighbours (a lone neighbour can be swapped for lv)
                if not bound_ok(mask, cur): return
                rec(mask & ~((1 << lv) | lnb), cur + 1)
                rem = lnb | (1 << lv) | adj[a.bit_length() - 1] | adj[b.bit_length() - 1]
                rec(mask & ~rem, cur + 2)
                return
            break
        if not bound_ok(mask, cur): return
        # branch on max-degree vertex, exclude first (measured faster:
        # it raises the incumbent sooner on these graph families)
        rec(mask & ~(1 << bv), cur)
        rec(mask & ~((1 << bv) | bnb), cur + 1)

    rec(comp, 0)
    return best

def solve_one(n, adj):
    # answer = n - (maximum independent set), summed over components
    mask = (1 << n) - 1
    mis = 0
    while mask:
        l = mask & -mask; comp = l; frontier = l
        while frontier:
            nxt = 0; f = frontier
            while f:
                b = f & -f; nxt |= adj[b.bit_length() - 1]; f ^= b
            frontier = nxt & mask & ~comp; comp |= frontier
        mis += mis_component(adj, comp)
        mask &= ~comp
    return n - mis

def main():
    indir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = [f for f in listdir(indir) if f.endswith(".in")][0]
    data = open(os.path.join(indir, name), "rb").read()
    nums = list(map(int, data.split()))
    t = nums[0] if nums else 0
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]; m = nums[pos + 1]; pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]; v = nums[pos + 1]; pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(solve_one(n, adj)))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")

main()
