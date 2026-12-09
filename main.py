import os
from _heapq import heappop, heappush

INF = 1 << 60
MASK = 32767  # node ids fit in 15 bits (N <= 25000)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"

    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        return

    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    if len(nums) < 3:
        n = m = q = 0
    else:
        n, m, q = nums[0], nums[1], nums[2]

    # Packed adjacency: edge = (w << 15) | v. Self-loops can never
    # improve a shortest path with nonnegative weights, so drop them.
    adj = [[] for _ in range(n)]
    max_w = 0
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        if u != v:
            adj[u].append((w << 15) | v)
            if w > max_w:
                max_w = w

    ans = ["-1"] * q
    groups = {}
    if m == 0:
        for i in range(q):
            s = nums[idx]
            t = nums[idx + 1]
            idx += 2
            if s == t:
                ans[i] = "0"
    else:
        # Group queries by source; each item packs (t << 16) | index
        # (Q <= 50000 fits in 16 bits). Repeated pairs share one search.
        for i in range(q):
            s = nums[idx]
            t = nums[idx + 1]
            idx += 2
            if s == t:
                ans[i] = "0"
            else:
                g = groups.get(s)
                packed = (t << 16) | i
                if g is None:
                    groups[s] = [packed]
                else:
                    g.append(packed)

    if groups:
        dial = max_w <= 64
        reuse = len(groups) * n > 1000000
        limit = n >> 5
        if limit < 8:
            limit = 8
        dist = [INF] * n if reuse else None
        touched = []
        pop = heappop
        push = heappush

        for s, g in groups.items():
            # Early stop only when unique targets are few relative to N,
            # or the group looks duplicate-heavy from its first items.
            rem = None
            if len(g) <= limit:
                rem = {p >> 16 for p in g}
            elif len({p >> 16 for p in g[:64]}) <= 16:
                uniq = {p >> 16 for p in g}
                if len(uniq) <= limit:
                    rem = uniq

            if not reuse:
                dist = [INF] * n
            dist[s] = 0
            if reuse:
                touched.append(s)

            if dial:
                # Dial's algorithm: buckets keyed by exact distance,
                # with a small heap over the live bucket distances.
                buckets = {0: [s]}
                bheap = [0]
                done = False
                while bheap and not done:
                    d = pop(bheap)
                    lst = buckets.pop(d, None)
                    if lst is None:
                        continue
                    while lst:
                        u = lst.pop()
                        if dist[u] != d:
                            continue
                        if rem is not None and u in rem:
                            rem.discard(u)
                            if not rem:
                                done = True
                                break
                        for e in adj[u]:
                            v = e & MASK
                            nd = d + (e >> 15)
                            if nd < dist[v]:
                                if reuse and dist[v] == INF:
                                    touched.append(v)
                                dist[v] = nd
                                b = buckets.get(nd)
                                if b is None:
                                    buckets[nd] = [v]
                                    push(bheap, nd)
                                else:
                                    b.append(v)
            elif rem is None and not reuse:
                # Fast path: packed heap entries (d << 15) | u, fresh dist.
                heap = [s]
                while heap:
                    code = pop(heap)
                    d = code >> 15
                    u = code & MASK
                    if d != dist[u]:
                        continue
                    for e in adj[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd < dist[v]:
                            dist[v] = nd
                            push(heap, (nd << 15) | v)
            else:
                # General path: optional early stop and/or reused dist
                # array reset through the touched list.
                heap = [s]
                while heap:
                    code = pop(heap)
                    d = code >> 15
                    u = code & MASK
                    if d != dist[u]:
                        continue
                    if rem is not None and u in rem:
                        rem.discard(u)
                        if not rem:
                            break
                    for e in adj[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd < dist[v]:
                            if reuse and dist[v] == INF:
                                touched.append(v)
                            dist[v] = nd
                            push(heap, (nd << 15) | v)

            for p in g:
                d = dist[p >> 16]
                if d != INF:
                    ans[p & 65535] = str(d)
            if reuse:
                for node in touched:
                    dist[node] = INF
                touched.clear()

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        if ans:
            f.write("\n".join(ans))
            f.write("\n")


if __name__ == "__main__":
    main()
