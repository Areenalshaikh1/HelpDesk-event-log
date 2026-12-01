"""Replay rules of Scenarios A and B (copied verbatim from tobe_replay.py, Assignment 2) as an importable module,
so that per-case rule counts can be recorded for the segment-level business value and ML targets."""
from datetime import timedelta
TERM = {"Closed", "RESOLVED", "VERIFIED", "INVALID", "DUPLICATE"}
WINDOW = timedelta(hours=72)


def shift(seq, i, delta):
    """move events i.. earlier by delta"""
    return seq[:i] + [(a, t - delta, r, m) for a, t, r, m in seq[i:]]


def scen_A(ev, stats):
    t0 = ev[0][1]
    seq = []
    for a, t, r in ev:
        if a == "Insert ticket":
            stats["insert_merged"] += 1; continue
        seq.append((a, t, r, True))
    acts = [e[0] for e in seq]
    if "Assign seriousness" not in acts:
        stats["registration_added"] += 1           # triage missing -> mandatory at registration
    else:
        fa = acts.index("Assign seriousness")
        if "Take in charge ticket" in acts[:fa] or "Resolve ticket" in acts[:fa]:
            stats["triage_moved"] += 1             # late triage moved to registration (no saving)
    out = [("Assign seriousness", t0, seq[0][2] if seq else "Unknown", True)]
    first = True
    j = 0
    while j < len(seq):
        a, t, r, m = seq[j]
        if a == "Assign seriousness":
            if first:
                first = False; j += 1; continue    # becomes the registration placed at t0
            prev = out[-1]
            if prev[0] == "Assign seriousness":    # immediate re-triage: its waiting gap disappears
                gap = t - prev[1]
                if gap.total_seconds() > 0:
                    seq = shift(seq, j + 1, gap); stats["wait_removed_d"] += gap.total_seconds() / 86400
            stats["retriage_removed"] += 1
            j += 1; continue
        out.append((a, t, r, m)); j += 1
    return out


def scen_B(ev, stats, c):
    seq = scen_A(ev, stats)
    # B3/B4: immediate repeats of Take in charge (re-assignment) and Resolve ticket (re-resolve) removed
    j = 1
    while j < len(seq):
        a, t, r, m = seq[j]
        if a in ("Take in charge ticket", "Resolve ticket") and seq[j - 1][0] == a:
            gap = t - seq[j - 1][1]
            stats["reassign_removed" if a == "Take in charge ticket" else "dup_resolve_removed"] += 1
            if gap.total_seconds() > 0:
                stats["wait_removed_d"] += gap.total_seconds() / 86400
            seq = seq[:j] + [(b, u - gap, q, n) for b, u, q, n in seq[j + 1:]]
            continue
        j += 1
    out = [("Create ticket", seq[0][1], "System", False)]
    j = 0
    owner = False
    while j < len(seq):
        a, t, r, m = seq[j]
        prev = out[-1]
        if a == "Take in charge ticket":
            owner = True
        if a == "Resolve ticket":
            if not owner:                                          # R1 block -> owner recorded first
                out.append(("Take in charge ticket", t, r, True)); stats["owner_added"] += 1; owner = True
            out.append((a, t, r, m))
            out.append(("Request confirmation", t, "System", False))
            nxt = seq[j + 1] if j + 1 < len(seq) else None
            if nxt is None:                                        # stopped at Resolve -> auto-close
                out.append(("Close ticket", t + WINDOW, "System", False)); stats["autoclose_of_stalled"] += 1
            elif nxt[0] in ("Closed", "RESOLVED", "VERIFIED"):
                gap = nxt[1] - t
                keep = min(gap, WINDOW)
                removed = gap - keep
                stats["closure_manual_replaced"] += 1
                stats["wait_removed_d"] += removed.total_seconds() / 86400
                out.append(("Close ticket", t + keep, "System", False))
                seq = shift(seq, j + 2, removed)
                j += 2; continue
            j += 1; continue
        if a in TERM:
            lab = "Reject ticket" if a in ("INVALID", "DUPLICATE") else "Close ticket"
            if prev[0] in ("Close ticket", "Reject ticket"):     # repeated terminal status
                gap = t - prev[1]; seq = shift(seq, j + 1, gap)
                stats["wait_removed_d"] += max(gap.total_seconds(), 0) / 86400
                stats["terminal_collapsed"] += 1; j += 1; continue
            if lab == "Close ticket":
                stats["closure_manual_replaced"] += 1
                out.append(("Close ticket", t, "System", False))
            else:
                out.append(("Reject ticket", t, r, True))
            j += 1; continue
        out.append((a, t, r, m)); j += 1
    return out


