"""Inference-only edge-intersection mask (Buildings revision, Reviewer 2 point 6).

Wraps the grammar/orthogonality mask of make_constraint_mask. While a room cycle is being written, a corner reference
is allowed only if the new edge (last corner -> candidate)
  * does not revisit a corner already in the cycle,
  * does not double back on the previous edge (collinear reversal),
  * does not touch or cross any earlier non-adjacent edge of the same cycle, and
  * does not properly cross (interior-interior, non-collinear) any edge of an earlier room ("global" check).
ROOM_END (closing edge last -> first corner) is allowed only under the same conditions. If every candidate would be
masked, the base mask is kept for that step and the event is counted (STATS["fallback"]). Training is unchanged.
"""
from __future__ import annotations
import torch
from plan2graph import wallcycle_codec as wc

STATS = {"steps": 0, "masked_tokens": 0, "fallback": 0}

def _o(a, b, c):
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (v > 0) - (v < 0)

def _on(a, b, c):  # c on segment ab (given collinear)
    return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

def touches(a, b, c, d):
    o1, o2, o3, o4 = _o(a, b, c), _o(a, b, d), _o(c, d, a), _o(c, d, b)
    if o1 != o2 and o3 != o4: return True
    return (o1 == 0 and _on(a, b, c)) or (o2 == 0 and _on(a, b, d)) or (o3 == 0 and _on(c, d, a)) or (o4 == 0 and _on(c, d, b))

def proper_cross(a, b, c, d):
    o1, o2, o3, o4 = _o(a, b, c), _o(a, b, d), _o(c, d, a), _o(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0

def spike(a, b, c):  # edges a->b, b->c reverse along the same line
    u = (b[0] - a[0], b[1] - a[1]); v = (c[0] - b[0], c[1] - b[1])
    return u[0] * v[1] - u[1] * v[0] == 0 and u[0] * v[0] + u[1] * v[1] < 0

def edge_ok(p, q, cyc_pts, prev_edges, closing=False):
    """p->q new edge; cyc_pts = corners of the current cycle in order (p = cyc_pts[-1])."""
    if p == q: return False
    if len(cyc_pts) >= 2 and spike(cyc_pts[-2], p, q): return False
    n = len(cyc_pts)
    segs = [(cyc_pts[i], cyc_pts[i + 1]) for i in range(n - 1)]
    for i, (a, b) in enumerate(segs):
        if i == n - 2: continue                      # previous edge (shares p), checked by spike
        if closing and i == 0: continue              # first edge shares q when closing
        if touches(p, q, a, b): return False
    if closing and n >= 2 and spike(p, q, cyc_pts[1]): return False
    for a, b in prev_edges:
        if proper_cross(p, q, a, b): return False
    return True

def wrap(base_mask, vocab):
    V = wc.V
    cref, role, nrole = vocab.get("cref", vocab["coord"]), vocab["role"], len(wc.ROLES)
    coord, g = vocab["coord"], vocab["grid"]

    def parse(seq):
        if V.SEC_ROOMS not in seq or V.SEC_OPEN in seq: return None
        ci = seq.index(V.SEC_CORNERS) + 1; ri = seq.index(V.SEC_ROOMS)
        cs = [(seq[i] - coord, seq[i + 1] - coord) for i in range(ci, ri - 1, 2)]
        rooms, cur, in_room = [], None, False
        for t in seq[ri + 1:]:
            if not in_room and role <= t < role + nrole: cur, in_room = [], True
            elif in_room and t == V.ROOM_END: rooms.append(cur); in_room = False
            elif in_room and cref <= t < cref + len(cs): cur.append(t - cref)
        if not in_room: return None
        prev_edges = []
        for r in rooms:
            pts = [cs[k] for k in r]
            prev_edges += [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))] if len(pts) >= 2 else []
        return cs, cur, prev_edges

    def mask_fn(x, logits):
        logits = base_mask(x, logits)
        for b in range(x.size(0)):
            st = parse(x[b].tolist())
            if st is None: continue
            cs, cur, prev_edges = st
            if not cur: continue
            STATS["steps"] += 1
            pts = [cs[k] for k in cur]; p = pts[-1]
            row = logits[b]; fin = torch.isfinite(row).nonzero().flatten().tolist()
            bad = []
            for t in fin:
                if cref <= t < cref + len(cs):
                    k = t - cref
                    if k in cur or not edge_ok(p, cs[k], pts, prev_edges): bad.append(t)
                elif t == V.ROOM_END:
                    if len(pts) >= 3 and not edge_ok(p, pts[0], pts, prev_edges, closing=True): bad.append(t)
            if bad and len(bad) < len(fin):
                row[torch.tensor(bad, device=row.device)] = float("-inf"); STATS["masked_tokens"] += len(bad)
            elif bad:
                STATS["fallback"] += 1
        return logits
    return mask_fn
