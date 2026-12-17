import os
import sys

# Futoshiki solver: bitmask domains, queue propagation, hidden singles, MRV.
# Domain of a cell is an int mask; bit v (1 << v) set means value v is possible.

_cache = {}

# Tables over every possible domain mask (bits 1..8): smallest/largest value
# present and population count. List lookups beat repeated bit_length calls.
_LOW = [0] * 512
_HIGH = [0] * 512
_POP = [0] * 512
for _m in range(1, 512):
    _LOW[_m] = (_m & -_m).bit_length() - 1
    _HIGH[_m] = _m.bit_length() - 1
    _POP[_m] = _m.bit_count()
del _m


def layout(n):
    """Peers and units for an n x n grid, cached across puzzles in a batch."""
    got = _cache.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(ps)
    units = []
    for r in range(n):
        units.append([r * n + c for c in range(n)])
    for c in range(n):
        units.append([r * n + c for r in range(n)])
    rows = [i // n for i in range(n * n)]
    cols = [i % n for i in range(n * n)]
    got = (peers, units, rows, cols)
    _cache[n] = got
    return got


def solve(n, grid, ineq):
    """grid: list of n*n ints (0 empty). ineq: list of (a, b) cell indices, a < b.
    Returns list of n*n solved values."""
    peers, units, rows, cols = layout(n)
    cells = n * n
    full = (1 << (n + 1)) - 2  # bits 1..n

    greater = [[] for _ in range(cells)]  # greater[a]: cells that must exceed a
    lesser = [[] for _ in range(cells)]   # lesser[b]: cells that must be below b
    degree = [0] * cells
    for a, b in ineq:
        greater[a].append(b)
        lesser[b].append(a)
        degree[a] += 1
        degree[b] += 1

    # Longest inequality chains give each cell a value window [lo, hi]:
    # a cell below a chain of length L cannot be <= L, and dually above.
    lo = [1] * cells
    hi = [n] * cells
    for _ in range(n):
        changed = False
        for a, b in ineq:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] > hi[b] - 1:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break

    dom = [0] * cells
    for i in range(cells):
        g = grid[i]
        if g:
            dom[i] = 1 << g
        else:
            dom[i] = full & (((1 << (hi[i] + 1)) - 1) ^ ((1 << lo[i]) - 1))

    def propagate(dom, stack):
        """Shrink domains to a fixed point. stack holds cells that just shrank.
        Returns False on contradiction."""
        low_t = _LOW
        high_t = _HIGH
        inqueue = bytearray(cells)
        # Units (rows then columns) whose cells shrank since the last
        # hidden-single scan; only those can hold a new hidden single.
        dirty = bytearray(2 * n)
        for i in stack:
            inqueue[i] = 1
            dirty[rows[i]] = 1
            dirty[n + cols[i]] = 1
        while True:
            while stack:
                i = stack.pop()
                inqueue[i] = 0
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    # Singleton: its value leaves the row and column.
                    nd_bit = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            pd &= nd_bit
                            if pd == 0:
                                return False
                            dom[p] = pd
                            dirty[rows[p]] = 1
                            dirty[n + cols[p]] = 1
                            if not inqueue[p]:
                                inqueue[p] = 1
                                stack.append(p)
                # Inequality bounds through this cell, filled or not:
                # a greater neighbour must exceed min(i); a lesser neighbour
                # must stay below max(i).
                if greater[i]:
                    # values above this cell's smallest possible value
                    keep = full & ~((1 << (low_t[d] + 1)) - 1)
                    for b in greater[i]:
                        bd = dom[b]
                        nb = bd & keep
                        if nb != bd:
                            if nb == 0:
                                return False
                            dom[b] = nb
                            dirty[rows[b]] = 1
                            dirty[n + cols[b]] = 1
                            if not inqueue[b]:
                                inqueue[b] = 1
                                stack.append(b)
                if lesser[i]:
                    keep = (1 << high_t[d]) - 1  # values below its largest
                    for a in lesser[i]:
                        ad = dom[a]
                        na = ad & keep
                        if na != ad:
                            if na == 0:
                                return False
                            dom[a] = na
                            dirty[rows[a]] = 1
                            dirty[n + cols[a]] = 1
                            if not inqueue[a]:
                                inqueue[a] = 1
                                stack.append(a)
            # Hidden singles: a value that fits in only one cell of a row or
            # column must go there. Also catches a value missing from a unit.
            pushed = False
            for u in range(2 * n):
                if not dirty[u]:
                    continue
                dirty[u] = 0
                unit = units[u]
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:
                    return False
                hidden = once & ~twice
                if hidden:
                    for i in unit:
                        d = dom[i]
                        h = d & hidden
                        if h and d != h:
                            # h is a single bit: this cell is its only home.
                            dom[i] = h
                            dirty[rows[i]] = 1
                            dirty[n + cols[i]] = 1
                            if not inqueue[i]:
                                inqueue[i] = 1
                                stack.append(i)
                            pushed = True
            if not pushed:
                return True

    def search(dom):
        # Branch on the open cell with fewest values (MRV); ties go to the
        # cell in the most inequalities.
        best = -1
        best_size = n + 1
        best_deg = -1
        for i in range(cells):
            d = dom[i]
            if d & (d - 1):
                size = _POP[d]
                if size < best_size or (size == best_size and degree[i] > best_deg):
                    best = i
                    best_size = size
                    best_deg = degree[i]
                    if size == 2 and degree[i] >= 4:
                        break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best]):
                solved = search(child)
                if solved is not None:
                    return solved
        return None

    # Only givens, inequality cells and window-trimmed cells can shrink
    # anything at the root; untouched full domains are inert.
    root = [i for i in range(cells)
            if grid[i] or degree[i] or lo[i] > 1 or hi[i] < n]
    if not propagate(dom, root):
        raise ValueError("unsatisfiable puzzle")
    solved = search(dom)
    return [d.bit_length() - 1 for d in solved]


_DIGITS = " 12345678"  # _DIGITS[v] is the character for value v


def run(data):
    nums = list(map(int, data.split()))
    pos = 1
    out_lines = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        solved = solve(n, grid, ineq)
        for r in range(n):
            out_lines.append(
                " ".join(map(_DIGITS.__getitem__, solved[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    # Grading: the batch is the only file in /input, answer to /output/<id>.out.
    # By hand (the brief's sample command): no /input file, use stdin/stdout.
    name = None
    try:
        for entry in sorted(os.listdir("/input")):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        name = None
    if name is None:
        sys.stdout.write(run(sys.stdin.buffer.read()))
        return
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    result = run(data)
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
