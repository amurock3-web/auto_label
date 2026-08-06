import numpy as np
from scipy.optimize import linear_sum_assignment

# ── cost weights ────────────────────────────────────
W_POSITION = 0.4
W_IOU      = 0.3
W_CLASS    = 0.2
W_SIZE     = 0.1

# max cost threshold — pairs above this are not matched
MAX_COST = 0.8

# ── helpers ─────────────────────────────────────────
def compute_iou(a, b):
    x1 = max(a['col_min'], b['col_min'])
    y1 = max(a['row_min'], b['row_min'])
    x2 = min(a['col_max'], b['col_max'])
    y2 = min(a['row_max'], b['row_max'])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = ((a['col_max']-a['col_min']) *
               (a['row_max']-a['row_min']))
    area_b = ((b['col_max']-b['col_min']) *
               (b['row_max']-b['row_min']))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0

def position_distance(a, b):
    dx = a['nx'] - b['nx']
    dy = a['ny'] - b['ny']
    return min(1.0, (dx**2 + dy**2) ** 0.5)

def size_difference(a, b):
    area_a = a['nw'] * a['nh']
    area_b = b['nw'] * b['nh']
    if area_a + area_b == 0:
        return 0
    return min(1.0, abs(area_a - area_b) /
               max(area_a, area_b))

def class_mismatch(a, b):
    return 0.0 if a['type'] == b['type'] else 1.0

def compute_cost(a, b):
    pos  = position_distance(a, b)
    iou  = 1 - compute_iou(a, b)
    cls  = class_mismatch(a, b)
    size = size_difference(a, b)
    return (W_POSITION * pos +
            W_IOU      * iou +
            W_CLASS    * cls +
            W_SIZE     * size)

# ── main matching function ───────────────────────────
def hungarian_match(list_a, list_b,
                    max_cost=MAX_COST):
    """
    Match elements from list_a (template) to
    list_b (production) using Hungarian algorithm.

    Returns:
        matches      — list of (a_elem, b_elem) pairs
        unmatched_a  — template elements with no match
        unmatched_b  — production elements with no match
    """
    if not list_a or not list_b:
        return [], list_a, list_b

    n = len(list_a)
    m = len(list_b)

    # build cost matrix n×m
    cost_matrix = np.zeros((n, m))
    for i, a in enumerate(list_a):
        for j, b in enumerate(list_b):
            cost_matrix[i, j] = compute_cost(a, b)

    print(f"  Cost matrix: {n}x{m}")
    print(f"  Min cost: {cost_matrix.min():.3f}")
    print(f"  Max cost: {cost_matrix.max():.3f}")

    # run Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # filter out pairs above max_cost threshold
    matches = []
    matched_a = set()
    matched_b = set()

    for r, c in zip(row_ind, col_ind):
        cost = cost_matrix[r, c]
        if cost <= max_cost:
            matches.append((list_a[r], list_b[c]))
            matched_a.add(r)
            matched_b.add(c)
            print(f"  Matched [{list_a[r]['type']}] "
                  f"→ [{list_b[c]['type']}] "
                  f"cost={cost:.3f}")
        else:
            print(f"  Rejected [{list_a[r]['type']}] "
                  f"→ [{list_b[c]['type']}] "
                  f"cost={cost:.3f} > {max_cost}")

    # find unmatched elements
    unmatched_a = [list_a[i] for i in range(n)
                   if i not in matched_a]
    unmatched_b = [list_b[j] for j in range(m)
                   if j not in matched_b]

    print(f"\n  Hungarian results:")
    print(f"  Matched:     {len(matches)}")
    print(f"  Unmatched A: {len(unmatched_a)}")
    print(f"  Unmatched B: {len(unmatched_b)}")

    return matches, unmatched_a, unmatched_b