import os
import sys

sys.setrecursionlimit(10000)


def greedy_mis_size(n, adj, passes):
    """Lower bound on the maximum independent set size: greedy passes
    in increasing-degree order, rotated. Also gives a vertex-cover
    upper bound of n - size."""
    full = (1 << n) - 1
    order = sorted(range(n), key=lambda v: adj[v].bit_count())
    doubled = order + order
    best = 0
    for start in range(min(n, passes)):
        cand = full
        cnt = 0
        for v in doubled[start:start + n]:
            if cand >> v & 1:
                cnt += 1
                cand &= ~adj[v] & ~(1 << v)
                if not cand:
                    break
        if cnt > best:
            best = cnt
    return best


def mvc_clique(n, adj):
    """Minimum vertex cover = n - maximum independent set.
    Maximum independent set = maximum clique in the complement graph,
    solved with bitmask branch-and-bound and greedy-colouring bounds
    (Tomita-style). Fast on medium/dense graphs."""
    full = (1 << n) - 1
    cadj = [full ^ adj[v] ^ (1 << v) for v in range(n)]
    best = greedy_mis_size(n, adj, 6)

    def expand(size, cand):
        nonlocal best
        # Greedy colouring of the complement graph restricted to cand:
        # colour classes are independent sets in the complement, so a
        # vertex coloured c can extend the clique by at most c.
        # Vertices are stored encoded as (vertex << 6) | colour.
        verts = []
        append = verts.append
        p = cand
        colour = 0
        while p:
            colour += 1
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                append((v << 6) | colour)
                p &= ~lsb
                avail &= ~lsb
                avail &= ~cadj[v]
        p = cand
        for idx in range(len(verts) - 1, -1, -1):
            code = verts[idx]
            if size + (code & 63) <= best:
                return
            v = code >> 6
            newp = p & cadj[v]
            if newp:
                expand(size + 1, newp)
            elif size + 1 > best:
                best = size + 1
            p &= ~(1 << v)

    expand(0, full)
    return n - best


def mvc_branch(n, adj):
    """Branch-and-bound vertex cover for sparse graphs: leaf reduction,
    matching lower bound, branch on a maximum-degree vertex
    (take it, or take all of its neighbours)."""
    # Upper bounds: greedy cover, and complement of a greedy
    # independent set; keep the tighter one.
    alive = (1 << n) - 1
    best = 0
    while True:
        bv = -1
        bd = 0
        mm = alive
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm &= ~lsb
            d = (adj[v] & alive).bit_count()
            if d > bd:
                bd = d
                bv = v
        if bd == 0:
            break
        best += 1
        alive &= ~(1 << bv)
    alt = n - greedy_mis_size(n, adj, 6)
    if alt < best:
        best = alt
    # Lower bound from a greedy packing of vertex-disjoint cliques:
    # a clique of size s needs s - 1 cover vertices. This closes
    # clique-like sparse graphs (e.g. rings of K4/K5) immediately,
    # where plain branching would explode.
    if n >= 14:
        alive = (1 << n) - 1
        lb = 0
        while alive:
            lsb = alive & -alive
            cand = adj[lsb.bit_length() - 1] & alive
            clique = lsb
            size = 1
            while cand:
                l2 = cand & -cand
                clique |= l2
                size += 1
                cand &= adj[l2.bit_length() - 1]
            if size > 1:
                lb += size - 1
            alive &= ~clique
        if lb >= best:
            return best

    def rec(alive, chosen):
        nonlocal best
        while True:
            if not alive:
                if chosen < best:
                    best = chosen
                return
            leaf_nb = -1
            maxd = 0
            maxv = -1
            deg_sum = 0
            mm = alive
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                mm &= ~lsb
                nb = adj[v] & alive
                d = nb.bit_count()
                deg_sum += d
                if d == 0:
                    alive &= ~lsb
                elif d == 1:
                    leaf_nb = nb.bit_length() - 1
                if d > maxd:
                    maxd = d
                    maxv = v
            if leaf_nb >= 0:
                # Some minimum cover contains the leaf's neighbour.
                chosen += 1
                alive &= ~(1 << leaf_nb)
                continue
            if not alive:
                if chosen < best:
                    best = chosen
                return
            break
        if chosen >= best:
            return
        # Cheap lower bound: each chosen vertex covers at most maxd
        # of the remaining deg_sum // 2 edges.
        if chosen + (deg_sum // 2 + maxd - 1) // maxd >= best:
            return
        # Stronger lower bound: size of a greedy maximal matching.
        used = 0
        match = 0
        mm = alive
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm &= ~lsb
            if used & lsb:
                continue
            nb = adj[v] & alive & ~used
            if nb:
                used |= lsb | (nb & -nb)
                match += 1
        if chosen + match >= best:
            return
        v = maxv
        nb = adj[v] & alive
        if nb.bit_count() <= 3:
            rec(alive & ~nb & ~(1 << v), chosen + nb.bit_count())
            rec(alive & ~(1 << v), chosen + 1)
        else:
            rec(alive & ~(1 << v), chosen + 1)
            rec(alive & ~nb & ~(1 << v), chosen + nb.bit_count())

    rec((1 << n) - 1, 0)
    return best


def solve_graph(n, adj):
    total = 0
    unseen = (1 << n) - 1
    while unseen:
        # Extract one connected component.
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            mm = frontier
            while mm:
                lsb = mm & -mm
                nxt |= adj[lsb.bit_length() - 1]
                mm &= ~lsb
            frontier = nxt & unseen & ~comp
            comp |= frontier
        unseen &= ~comp
        if comp == (1 << n) - 1:
            # Whole graph is one component: no relabelling needed.
            k = n
            sub = adj
            deg_sum = 0
            for v in range(n):
                deg_sum += adj[v].bit_count()
        else:
            verts = []
            mm = comp
            while mm:
                lsb = mm & -mm
                verts.append(lsb.bit_length() - 1)
                mm &= ~lsb
            k = len(verts)
            if k == 1:
                continue
            pos = {v: i for i, v in enumerate(verts)}
            sub = [0] * k
            deg_sum = 0
            for i, v in enumerate(verts):
                nb = adj[v] & comp
                deg_sum += nb.bit_count()
                m = 0
                while nb:
                    lsb = nb & -nb
                    m |= 1 << pos[lsb.bit_length() - 1]
                    nb &= ~lsb
                sub[i] = m
        # Sparse components go to branch-and-bound vertex cover: the
        # complement-clique colouring bound is weak there (e.g. rings
        # of odd cycles), while branching is strong. Dense components
        # go to the clique solver, where branching would explode.
        if 2 * deg_sum <= 9 * k:  # average degree <= 4.5
            # Triangle-rich sparse graphs (rings of small cliques)
            # explode the branch-and-bound but are trivial for the
            # clique solver; triangle-poor sparse graphs (rings of
            # odd cycles) are the opposite. Count triangles, with
            # early exit, to route between them.
            triangles = 0
            limit = (k + 1) // 2
            for u in range(k):
                higher = sub[u] & ~((1 << (u + 1)) - 1)
                mm = higher
                while mm:
                    lsb = mm & -mm
                    v = lsb.bit_length() - 1
                    mm &= ~lsb
                    triangles += (sub[u] & sub[v] & ~((1 << (v + 1)) - 1)).bit_count()
                if triangles >= limit:
                    break
            if triangles >= limit:
                total += mvc_clique(k, sub)
            else:
                total += mvc_branch(k, sub)
        else:
            total += mvc_clique(k, sub)
    return total


def main():
    names = [f for f in os.listdir('/input') if f.endswith('.in')]
    name = names[0]
    with open('/input/' + name, 'rb') as fh:
        data = list(map(int, fh.read().split()))
    out = []
    if data:
        t = data[0]
        i = 1
        for _ in range(t):
            n = data[i]
            m = data[i + 1]
            i += 2
            adj = [0] * n
            forced = 0
            for _ in range(m):
                u = data[i]
                v = data[i + 1]
                i += 2
                if u == v:
                    forced |= 1 << u
                else:
                    adj[u] |= 1 << v
                    adj[v] |= 1 << u
            if forced:
                # A self-loop forces its vertex into every cover.
                cnt = forced.bit_count()
                keep = [v for v in range(n) if not (forced >> v & 1)]
                pos = {v: j for j, v in enumerate(keep)}
                sub = [0] * len(keep)
                for j, v in enumerate(keep):
                    nb = adj[v] & ~forced
                    mmask = 0
                    while nb:
                        lsb = nb & -nb
                        mmask |= 1 << pos[lsb.bit_length() - 1]
                        nb &= ~lsb
                    sub[j] = mmask
                out.append(str(cnt + solve_graph(len(keep), sub)))
            else:
                out.append(str(solve_graph(n, adj)))
    os.makedirs('/output', exist_ok=True)
    out_path = '/output/' + name[:-3] + '.out'
    with open(out_path, 'w') as fh:
        fh.write('\n'.join(out) + ('\n' if out else ''))
    os.chmod(out_path, 0o644)


if __name__ == '__main__':
    main()
