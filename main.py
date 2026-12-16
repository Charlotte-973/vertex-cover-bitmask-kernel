"""Exact minimum vertex cover sizes for a batch of small graphs.

Strategy, per connected component:
  * dense parts: minimum cover = vertices outside a maximum
    independent set, and that set is a maximum clique of the
    complement graph, searched with a greedy-colouring bound;
  * sparse parts: branch on a highest-degree vertex (take it, or
    take every neighbour), with leaf reduction and a matching
    lower bound to prune.
All adjacency is held in Python integers used as bitmasks, so set
operations are single machine-level bigint ops.
"""
import os
import sys

sys.setrecursionlimit(100000)


def greedy_independent_floor(size, neighbours, rounds=6):
    """A cheap lower bound on the independence number.

    Repeatedly sweep vertices from lowest degree upwards, keeping a
    vertex whenever none of its neighbours was kept; rotate the
    sweep start between rounds and keep the best tally.
    """
    rank = sorted(range(size), key=lambda v: neighbours[v].bit_count())
    ring = rank + rank
    champion = 0
    for offset in range(min(size, rounds)):
        pool = (1 << size) - 1
        tally = 0
        for v in ring[offset:offset + size]:
            if pool & (1 << v):
                tally += 1
                pool &= ~neighbours[v]
                pool &= ~(1 << v)
                if not pool:
                    break
        if tally > champion:
            champion = tally
    return champion


def cover_via_clique(size, neighbours):
    """Dense route: colour-bounded maximum clique on the complement."""
    everything = (1 << size) - 1
    complement = [everything ^ neighbours[v] ^ (1 << v) for v in range(size)]
    record = [greedy_independent_floor(size, neighbours)]

    def grow(depth, candidates):
        # Colour candidates greedily; a vertex painted with colour c
        # can add at most c more clique members, which prunes hard.
        painted = []
        leftover = candidates
        colour = 0
        while leftover:
            colour += 1
            layer = leftover
            while layer:
                bit = layer & -layer
                v = bit.bit_length() - 1
                painted.append((v, colour))
                leftover &= ~bit
                layer &= ~bit
                layer &= ~complement[v]
        pool = candidates
        for v, bound in reversed(painted):
            if depth + bound <= record[0]:
                return
            nxt = pool & complement[v]
            if nxt:
                grow(depth + 1, nxt)
            elif depth + 1 > record[0]:
                record[0] = depth + 1
            pool &= ~(1 << v)

    grow(0, everything)
    return size - record[0]


def cover_via_branching(size, neighbours):
    """Sparse route: branch-and-bound directly on the cover."""
    # Starting ceiling: greedily take the busiest vertex, or take the
    # complement of a greedy independent set, whichever is smaller.
    remaining = (1 << size) - 1
    ceiling = 0
    while remaining:
        busiest, degree = -1, 0
        scan = remaining
        while scan:
            bit = scan & -scan
            v = bit.bit_length() - 1
            scan &= ~bit
            d = (neighbours[v] & remaining).bit_count()
            if d > degree:
                busiest, degree = v, d
        if degree == 0:
            break
        ceiling += 1
        remaining &= ~(1 << busiest)
    ceiling = min(ceiling, size - greedy_independent_floor(size, neighbours))

    # A packing of disjoint cliques bounds the cover from below:
    # a clique of s vertices needs s-1 of them in any cover. This
    # settles clique-ring shaped sparse graphs at once.
    if size >= 14:
        pool = (1 << size) - 1
        floor = 0
        while pool:
            seed = pool & -pool
            reach = neighbours[seed.bit_length() - 1] & pool
            clique, width = seed, 1
            while reach:
                bit = reach & -reach
                clique |= bit
                width += 1
                reach &= neighbours[bit.bit_length() - 1]
            if width > 1:
                floor += width - 1
            pool &= ~clique
        if floor >= ceiling:
            return ceiling

    best = [ceiling]

    def search(alive, taken):
        while True:
            if not alive:
                best[0] = min(best[0], taken)
                return
            leaf_neighbour = -1
            busiest, degree, edge_ends = -1, 0, 0
            scan = alive
            while scan:
                bit = scan & -scan
                v = bit.bit_length() - 1
                scan &= ~bit
                inside = neighbours[v] & alive
                d = inside.bit_count()
                edge_ends += d
                if d == 0:
                    alive &= ~bit
                elif d == 1:
                    leaf_neighbour = inside.bit_length() - 1
                if d > degree:
                    busiest, degree = v, d
            if leaf_neighbour >= 0:
                # Some optimal cover uses a leaf's only neighbour.
                taken += 1
                alive &= ~(1 << leaf_neighbour)
                continue
            if not alive:
                best[0] = min(best[0], taken)
                return
            break
        if taken >= best[0]:
            return
        edges = edge_ends // 2
        if taken + (edges + degree - 1) // degree >= best[0]:
            return
        # Maximal matching: its edges need distinct cover vertices.
        matched, pairs, scan = 0, 0, alive
        while scan:
            bit = scan & -scan
            v = bit.bit_length() - 1
            scan &= ~bit
            if matched & bit:
                continue
            options = neighbours[v] & alive & ~matched
            if options:
                matched |= bit | (options & -options)
                pairs += 1
        if taken + pairs >= best[0]:
            return
        around = neighbours[busiest] & alive
        # Try the cheaper-looking side first so the ceiling drops
        # early: taking the vertex costs 1, taking its neighbours
        # costs their count.
        if around.bit_count() <= 3:
            search(alive & ~around & ~(1 << busiest), taken + around.bit_count())
            search(alive & ~(1 << busiest), taken + 1)
        else:
            search(alive & ~(1 << busiest), taken + 1)
            search(alive & ~around & ~(1 << busiest), taken + around.bit_count())

    search((1 << size) - 1, 0)
    return best[0]


def component_cover(size, neighbours):
    """Split into components, route each to the solver that fits."""
    answer = 0
    unseen = (1 << size) - 1
    while unseen:
        seed = unseen & -unseen
        members, frontier = seed, seed
        while frontier:
            spread = 0
            scan = frontier
            while scan:
                bit = scan & -scan
                spread |= neighbours[bit.bit_length() - 1]
                scan &= ~bit
            frontier = spread & unseen & ~members
            members |= frontier
        unseen &= ~members
        if members == (1 << size) - 1:
            count, local = size, neighbours
            degree_total = sum(nb.bit_count() for nb in neighbours)
        else:
            labels = []
            scan = members
            while scan:
                bit = scan & -scan
                labels.append(bit.bit_length() - 1)
                scan &= ~bit
            count = len(labels)
            if count == 1:
                continue
            place = {v: i for i, v in enumerate(labels)}
            local = [0] * count
            degree_total = 0
            for i, v in enumerate(labels):
                inside = neighbours[v] & members
                degree_total += inside.bit_count()
                mask = 0
                while inside:
                    bit = inside & -inside
                    mask |= 1 << place[bit.bit_length() - 1]
                    inside &= ~bit
                local[i] = mask
        if 2 * degree_total > 9 * count:
            answer += cover_via_clique(count, local)
            continue
        # Sparse but triangle-rich (rings of small cliques) suits the
        # clique route; triangle-poor (rings of odd cycles) suits
        # branching. Count triangles with an early stop.
        triangles, threshold = 0, (count + 1) // 2
        for u in range(count):
            above_u = local[u] & ~((1 << (u + 1)) - 1)
            scan = above_u
            while scan:
                bit = scan & -scan
                v = bit.bit_length() - 1
                scan &= ~bit
                triangles += (local[u] & local[v] & ~((1 << (v + 1)) - 1)).bit_count()
            if triangles >= threshold:
                break
        if triangles >= threshold:
            answer += cover_via_clique(count, local)
        else:
            answer += cover_via_branching(count, local)
    return answer


def solve_batch(numbers):
    """Walk the flat integer stream: T, then T graphs of N M + edges."""
    results = []
    if not numbers:
        return results
    cursor = 1
    for _ in range(numbers[0]):
        size, edge_lines = numbers[cursor], numbers[cursor + 1]
        cursor += 2
        neighbours = [0] * size
        forced = 0
        for _ in range(edge_lines):
            u, v = numbers[cursor], numbers[cursor + 1]
            cursor += 2
            if u == v:
                forced |= 1 << u
            else:
                neighbours[u] |= 1 << v
                neighbours[v] |= 1 << u
        if not forced:
            results.append(component_cover(size, neighbours))
            continue
        # A self-loop pins its vertex into every cover; drop those
        # vertices and solve what is left of the graph.
        keep = [v for v in range(size) if not (forced >> v) & 1]
        place = {v: i for i, v in enumerate(keep)}
        reduced = [0] * len(keep)
        for i, v in enumerate(keep):
            inside = neighbours[v] & ~forced
            mask = 0
            while inside:
                bit = inside & -inside
                mask |= 1 << place[bit.bit_length() - 1]
                inside &= ~bit
            reduced[i] = mask
        results.append(forced.bit_count() + component_cover(len(keep), reduced))
    return results


def main():
    batch = [name for name in os.listdir("/input") if name.endswith(".in")][0]
    with open("/input/" + batch, "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    lines = [str(value) for value in solve_batch(numbers)]
    os.makedirs("/output", exist_ok=True)
    target = "/output/" + batch[:-3] + ".out"
    with open(target, "w") as handle:
        handle.write("\n".join(lines) + ("\n" if lines else ""))
    os.chmod(target, 0o644)


if __name__ == "__main__":
    main()
