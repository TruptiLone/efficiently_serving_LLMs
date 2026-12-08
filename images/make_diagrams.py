"""Draws the concept diagrams used in the README and notebooks.
Run:  python images/make_diagrams.py   (needs matplotlib)"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, BG = "#1f2937", "#6b7280", "#ffffff"
TEAL, TEAL_L = "#0f766e", "#ccfbf1"
AMBER, AMBER_L = "#b45309", "#fef3c7"
VIOLET, VIOLET_L = "#6d28d9", "#ede9fe"
GREY_L = "#e5e7eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def box(ax, x, y, w, h, text="", fc=GREY_L, ec=INK, tc=INK, fs=11, bold=False, r=0.08, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
                fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, c=MUTED, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 color=c, lw=lw))


def canvas(w, h, title, sub=None):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax.text(0.3, h - 0.45, title, fontsize=16, weight="bold", color=INK, va="center")
    if sub:
        ax.text(0.3, h - 0.85, sub, fontsize=10.5, color=MUTED, va="center")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# 1. Autoregressive loop --------------------------------------------------
def autoregressive():
    fig, ax = canvas(14, 4.6, "Lesson 1 · One token at a time",
                     "Each step: run the model, pick the next token, append it, repeat.")
    words = ["The", "quick", "brown", "fox", "jumped", "over", "the"]
    nexts = [" fence", " and", " ran"]
    base = 7
    for step in range(3):
        y = 2.75 - step * 0.95
        ax.text(0.3, y + 0.3, f"step {step+1}", color=MUTED, fontsize=10, va="center")
        x = 1.2
        for i, w in enumerate(words + [n.strip() for n in nexts[:step]]):
            new = i >= base
            ww = 0.62 + 0.06 * len(w)
            box(ax, x, y, ww, 0.6, w, fc=AMBER_L if new else GREY_L,
                ec=AMBER if new else "#9ca3af", fs=10)
            x += ww + 0.06
        arrow(ax, x + 0.1, y + 0.3, x + 0.9, y + 0.3, c=TEAL)
        box(ax, x + 0.95, y + 0.05, 1.05, 0.5, "GPT-2", fc=TEAL_L, ec=TEAL, tc=TEAL, fs=9, bold=True)
        arrow(ax, x + 2.05, y + 0.3, x + 2.6, y + 0.3, c=TEAL)
        box(ax, x + 2.65, y, 1.0, 0.6, nexts[step].strip(), fc=AMBER, ec=AMBER, tc="white", bold=True, fs=10)
    ax.text(0.3, 0.15, "Orange = tokens the model generated and fed back in as input (autoregressive).",
            color=MUTED, fontsize=9.5)
    save(fig, "l1_autoregressive.png")


# 2 & 3. KV cache prefill / decode ----------------------------------------
def grid(ax, x, y, rows, cols, cell, fc, ec, hl_rows=(), hl_fc=None, hl_ec=None, label=None):
    for r in range(rows):
        for c in range(cols):
            hl = r in hl_rows
            ax.add_patch(plt.Rectangle((x + c * cell, y + (rows - 1 - r) * cell), cell * 0.92, cell * 0.92,
                                       fc=hl_fc if hl else fc, ec=hl_ec if hl else ec, lw=0.8))
    if label:
        ax.text(x + cols * cell / 2, y + rows * cell + 0.15, label, ha="center", fontsize=12,
                weight="bold", color=INK)


def kv_diagram(phase):
    prefill = phase == "prefill"
    title = "Lesson 1 · KV cache, prefill" if prefill else "Lesson 1 · KV cache, decode"
    sub = ("All prompt tokens go in together. k and v for every token are computed and SAVED."
           if prefill else
           "Only the newest token goes in. Old k, v rows come from the cache; one new row is added.")
    fig, ax = canvas(10, 6.2, title, sub)
    cell, cols = 0.32, 4
    toks = ["The", "quick", "brown"] if prefill else ["fox"]
    n_cached = 0 if prefill else 3
    # input tokens
    for i, t in enumerate(toks):
        box(ax, 0.6 + i * 1.15, 0.35, 1.0, 0.45, t, fc=INK, ec=INK, tc="white", fs=10, r=0.2)
    # q
    qrows = len(toks)
    grid(ax, 0.9, 1.4, qrows, cols, cell, VIOLET_L, VIOLET, label="q (query)")
    # k, v
    rows = n_cached + len(toks)
    cached = tuple(range(n_cached))
    for lx, name in [(3.4, "k (key)"), (5.6, "v (value)")]:
        grid(ax, lx, 1.4, rows, cols, cell, TEAL_L, TEAL, hl_rows=cached, hl_fc=AMBER_L, hl_ec=AMBER, label=name)
    arrow(ax, 1.3, 0.85, 1.4, 1.35, c=MUTED)
    arrow(ax, 1.8, 0.85, 3.9, 1.35, c=MUTED)
    arrow(ax, 2.0, 0.85, 6.1, 1.35, c=MUTED)
    # attention box
    top = 1.4 + max(rows, qrows) * cell + 0.55
    box(ax, 2.3, top, 3.6, 0.6, "softmax(q·kᵀ + causal mask) · v", fc="white", ec=INK, fs=10.5)
    arrow(ax, 1.55, 1.4 + qrows * cell + 0.3, 2.6, top, c=VIOLET)
    arrow(ax, 4.05, 1.4 + rows * cell + 0.3, 4.05, top, c=TEAL)
    arrow(ax, 6.25, 1.4 + rows * cell + 0.3, 5.6, top, c=TEAL)
    out_rows = len(toks)
    grid(ax, 3.45, top + 1.0, out_rows, cols, cell, GREY_L, "#9ca3af")
    arrow(ax, 4.1, top + 0.6, 4.1, top + 0.98, c=INK)
    ax.text(3.45 + cols * cell + 0.15, top + 1.0 + out_rows * cell / 2, "output rows → next token",
            fontsize=9.5, color=MUTED, va="center")
    # side notes
    nx = 7.6
    if prefill:
        notes = [("Work", "all prompt tokens at once"), ("Bound by", "compute (big matmuls)"),
                 ("Sets", "TTFT"), ("Saves", "k, v → KV cache")]
    else:
        notes = [("Work", "1 token per step"), ("Bound by", "memory bandwidth"),
                 ("Sets", "TPOT"), ("Reuses", "cached k, v (amber)")]
    for i, (a, b) in enumerate(notes):
        y = 4.3 - i * 0.75
        ax.text(nx, y, a, fontsize=9.5, color=MUTED)
        ax.text(nx, y - 0.3, b, fontsize=11, color=INK, weight="bold")
    if not prefill:
        box(ax, 7.6, 0.35, 2.2, 0.45, "amber = KV cache", fc=AMBER_L, ec=AMBER, fs=9.5)
    save(fig, f"l1_kv_{phase}.png")


# 4. Throughput vs latency timelines --------------------------------------
def panel(ax, x0, title, color, rows, total, lat, thr, lat_tag, thr_tag):
    """rows = (label, arrive, start, end). One time unit = 1.25 inches."""
    scale = 1.25
    ax.text(x0, 5.3, title, fontsize=12.5, weight="bold", color=color)
    box(ax, x0 - 0.1, 1.4, 3.4 * scale + 0.2, 3.65, fc="#f9fafb", ec="#e5e7eb", r=0.12)
    ax.text(x0 + 3.35 * scale, 1.55, "LLM server", ha="right", fontsize=10, color=MUTED, weight="bold")
    for i, (label, arrive, start, end) in enumerate(rows):
        y = 4.15 - i * 1.0
        if start > arrive:
            box(ax, x0 + arrive * scale, y, (start - arrive) * scale, 0.45, "idle" if start - arrive > 0.3 else "", fc="#9ca3af",
                ec="#9ca3af", tc="white", fs=8.5, r=0.04)
        box(ax, x0 + start * scale, y, (end - start) * scale, 0.45, "active", fc=TEAL, ec=TEAL,
            tc="white", fs=8.5, r=0.04)
        ax.annotate("", xy=(x0 + end * scale, y + 0.62), xytext=(x0 + arrive * scale, y + 0.62),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
        ax.text(x0 + (arrive + end) / 2 * scale, y + 0.72, f"{end - arrive:g} s", ha="center",
                fontsize=9, color=INK)
        ax.plot([x0 + arrive * scale] * 2, [1.15, y], color=AMBER, lw=1.2, ls=":")
        ax.text(x0 + arrive * scale, 0.95 - (i % 2) * 0.28, label, ha="center", fontsize=8.5, color=AMBER)
    ax.text(x0, 0.25, f"avg latency  {lat}", fontsize=11, color=INK, weight="bold")
    ax.text(x0 + 3.2, 0.25, lat_tag, fontsize=10, color="#b91c1c" if lat_tag == "▲ worse" else MUTED)
    ax.text(x0, -0.15, f"throughput   {thr}", fontsize=11, color=INK, weight="bold")
    ax.text(x0 + 3.2, -0.15, thr_tag, fontsize=10, color="#15803d" if thr_tag == "▲ better" else MUTED)
    ax.text(x0, -0.5, f"all 3 done after {total:g} s", fontsize=9, color=MUTED)


def throughput_latency():
    fig, ax = canvas(10.5, 6.6, "Lesson 2 · Throughput vs latency",
                     "Same 3 requests (dotted line = when each user sends it). Course example numbers.")
    ax.set_ylim(-0.7, 6.6)
    panel(ax, 0.5, "A. One at a time (no batching)", TEAL,
          [("quick brown fox", 0, 0, 1.0), ("The rain", 0.8, 1.0, 2.0), ("What comes up", 1.6, 2.0, 3.0)],
          3.0, "1.2 s/req", "1 req/s", "", "")
    panel(ax, 5.6, "B. Wait for all 3, then batch", VIOLET,
          [("quick brown fox", 0, 1.4, 2.4), ("The rain", 0.8, 1.4, 2.4), ("What comes up", 1.4, 1.4, 2.4)],
          2.4, "1.67 s/req", "1.25 req/s", "▲ worse", "▲ better")
    save(fig, "l2_throughput_vs_latency.png")


# 5. Left padding ---------------------------------------------------------
def padding():
    fig, ax = canvas(10, 3.9, "Lesson 2 · Making a batch with left padding",
                     "Short prompts get PAD tokens on the LEFT so every row ends at the same edge.")
    rows = [["The", "quick", "brown", "fox", "jumped", "over", "the"],
            ["PAD", "PAD", "The", "rain", "in", "Spain", "falls"],
            ["PAD", "PAD", "PAD", "What", "comes", "up", "must"]]
    nxt = ["fence", "on", "be"]
    for r, row in enumerate(rows):
        y = 2.2 - r * 0.7
        for c, w in enumerate(row):
            pad = w == "PAD"
            box(ax, 0.4 + c * 1.0, y, 0.92, 0.5, w, fc="white" if pad else GREY_L,
                ec="#d1d5db" if pad else "#9ca3af", tc=MUTED if pad else INK, fs=9.5)
            ax.text(0.86 + c * 1.0, y - 0.13, "0" if pad else "1", ha="center", fontsize=7.5,
                    color=AMBER if pad else TEAL)
        arrow(ax, 7.4, y + 0.25, 8.1, y + 0.25, c=TEAL)
        box(ax, 8.2, y, 1.1, 0.5, nxt[r], fc=AMBER, ec=AMBER, tc="white", bold=True, fs=10)
    ax.text(0.4, 0.05, "Small numbers = attention mask (0 = ignore). New tokens are appended on the right.",
            fontsize=9.5, color=MUTED)
    save(fig, "l2_left_padding.png")


# 6. Static vs continuous batching ----------------------------------------
def static_vs_continuous():
    fig, ax = canvas(11, 6.8, "Lesson 3 · Static vs continuous batching",
                     "Batch of 4 slots. One long request (L) and many short ones (s). Each cell = one token step.")
    steps = 14
    cw = 0.5
    x0 = 1.6

    def draw(y0, grid_rows, title, color):
        ax.text(0.3, y0 + 0.55, title, fontsize=12, weight="bold", color=color)
        for r, row in enumerate(grid_rows):
            y = y0 - r * 0.45
            ax.text(x0 - 0.15, y + 0.17, f"slot {r+1}", ha="right", fontsize=9, color=MUTED, va="center")
            for c in range(steps):
                v = row[c] if c < len(row) else ""
                fc = {"L": VIOLET, "": "white", ".": GREY_L}.get(v, TEAL)
                ax.add_patch(plt.Rectangle((x0 + c * cw, y), cw * 0.92, 0.36, fc=fc,
                                           ec="#d1d5db", lw=0.6))
                if v and v not in ".":
                    ax.text(x0 + c * cw + cw * 0.46, y + 0.18, v, ha="center", va="center",
                            fontsize=7.5, color="white")

    L = ["L"] * 12
    static = [L, ["s1"] * 3 + ["."] * 9 + ["s4"] * 2, ["s2"] * 3 + ["."] * 9 + ["s5"] * 2,
              ["s3"] * 3 + ["."] * 9 + ["s6"] * 2]
    cont = [L, ["s1"] * 3 + ["s4"] * 3 + ["s7"] * 3, ["s2"] * 3 + ["s5"] * 3 + ["s8"] * 3,
            ["s3"] * 3 + ["s6"] * 3 + ["s9"] * 3]
    draw(4.4, static, "Static: short requests finish, but their slots sit idle until L is done", AMBER)
    draw(1.9, cont, "Continuous: a finished slot is refilled from the queue at the next step", TEAL)
    ax.text(x0 + steps * cw + 0.2, 3.75, "grey = wasted slot\ns4-s6 start only\nat step 13",
            fontsize=9, color=INK, va="center")
    ax.text(x0 + steps * cw + 0.2, 1.25, "no idle slots\n9 short requests\ndone by step 9",
            fontsize=9, color=INK, va="center")
    save(fig, "l3_static_vs_continuous.png")


# 7. Continuous batching loop ---------------------------------------------
def cb_loop():
    fig, ax = canvas(10, 3.7, "Lesson 3 · The continuous batching loop",
                     "Repeated every token step until the queue is empty and every request is finished.")
    steps = [("Queue", "requests waiting", GREY_L, INK), ("Prefill", "new requests\n(own batch)", VIOLET_L, VIOLET),
             ("Merge", "left-pad +\nconcat", AMBER_L, AMBER), ("Decode", "1 token for\neveryone", TEAL_L, TEAL),
             ("Filter", "drop finished,\ntrim padding", AMBER_L, AMBER)]
    for i, (t, s, fc, ec) in enumerate(steps):
        x = 0.3 + i * 1.95
        box(ax, x, 0.9, 1.6, 1.3, "", fc=fc, ec=ec, lw=1.6)
        ax.text(x + 0.8, 1.85, t, ha="center", fontsize=12, weight="bold", color=ec)
        ax.text(x + 0.8, 1.3, s, ha="center", va="center", fontsize=9, color=INK)
        if i < len(steps) - 1:
            arrow(ax, x + 1.62, 1.55, x + 1.93, 1.55, c=INK)
    ax.add_patch(FancyArrowPatch((8.9, 0.88), (1.1, 0.88), connectionstyle="arc3,rad=-0.15",
                                 arrowstyle="-|>", mutation_scale=12, color=TEAL, lw=1.4))
    ax.text(5.0, 0.05, "next step: free slots are refilled from the queue", ha="center", fontsize=9, color=TEAL)
    save(fig, "l3_loop.png")


# 8. Three ways to serve the same 3 requests --------------------------------
def token_bar(ax, x, y, segs, scale, h=0.42):
    """segs = list of (kind, duration, label); kind in prefill/decode/idle/pause."""
    for kind, d, lab in segs:
        fc = {"prefill": TEAL, "decode": "#14b8a6", "idle": "#9ca3af", "pause": "#4b5563"}[kind]
        ax.add_patch(plt.Rectangle((x, y), d * scale - 0.02, h, fc=fc, ec="white", lw=0.8))
        if lab:
            ax.text(x + d * scale / 2, y + h / 2, lab, ha="center", va="center", fontsize=7.5, color="white")
        x += d * scale
    return x


def three_way():
    fig, ax = canvas(13, 10.2, "Lesson 3 · Same 3 requests, three ways to serve them",
                     "Each small box = one token step (1 = prefill, 2-8 = decode). Course example numbers.")
    scale, x0 = 2.6, 2.3
    P, D = 0.3, 0.1
    tokens = lambda: [("prefill", P, "1")] + [("decode", D, str(i)) for i in range(2, 9)]
    names = ["quick brown fox", "The rain", "What comes up"]

    def panel(ytop, title, color, rows, lat, thr, lat_note, thr_note, lats):
        ax.text(0.3, ytop, title, fontsize=12.5, weight="bold", color=color)
        for i, (arrive, segs) in enumerate(rows):
            y = ytop - 0.75 - i * 0.62
            ax.text(x0 - 0.15, y + 0.21, names[i], ha="right", va="center", fontsize=9, color=INK)
            end = token_bar(ax, x0 + arrive * scale, y, segs, scale)
            ax.plot([x0 + arrive * scale] * 2, [y - 0.05, y + 0.47], color=AMBER, lw=2)
            ax.text(end + 0.08, y + 0.21, f"{lats[i]} s", va="center", fontsize=8.5, color=MUTED)
        mx = x0 + 3.25 * scale + 0.3
        ax.text(mx, ytop - 0.85, f"avg latency  {lat}", fontsize=10.5, weight="bold", color=INK)
        ax.text(mx, ytop - 1.2, lat_note, fontsize=9, color=MUTED)
        ax.text(mx, ytop - 1.65, f"throughput   {thr}", fontsize=10.5, weight="bold", color=INK)
        ax.text(mx, ytop - 2.0, thr_note, fontsize=9, color=MUTED)

    # A: one at a time
    a = [(0.0, tokens()),
         (0.8, [("idle", 0.2, "")] + tokens()),
         (1.6, [("idle", 0.4, "")] + tokens())]
    panel(8.9, "A. One at a time (no batching)", TEAL, a, "1.2 s/req", "1 req/s",
          "each request waits its turn", "server does 1 thing at a time", ["1.0", "1.2", "1.4"])
    # B: synchronous
    b = [(0.0, [("idle", 1.4, "idle")] + tokens()),
         (0.8, [("idle", 0.6, "idle")] + tokens()),
         (1.4, tokens())]
    panel(6.05, "B. Synchronous batching (wait, then run together)", AMBER, b, "1.67 s/req", "1.25 req/s",
          "▲ worse: early users wait", "▲ better: 3 done by 2.4 s", ["2.4", "1.6", "1.0"])
    # C: continuous
    c = [(0.0, [("prefill", P, "1")] + [("decode", D, str(i)) for i in range(2, 7)] + [("pause", P, "")]
          + [("decode", D, str(i)) for i in (7, 8)]),
         (0.8, [("prefill", P, "1")] + [("decode", D, str(i)) for i in range(2, 7)] + [("pause", P, "")]
          + [("decode", D, str(i)) for i in (7, 8)]),
         (1.6, tokens())]
    panel(3.2, "C. Continuous batching (join at the next token step)", VIOLET, c, "1.17 s/req", "1.25 req/s",
          "▼ best: no waiting to start", "same as B, better with mixed lengths", ["1.25", "1.25", "1.0"])
    # legend
    lx = 0.3
    for kind, lab in [("prefill", "prefill (first token)"), ("decode", "decode step"),
                      ("idle", "waiting / idle"), ("pause", "paused while a new request prefills")]:
        token_bar(ax, lx, 0.1, [(kind, 0.12, "")], 2.6, h=0.3)
        ax.text(lx + 0.4, 0.25, lab, va="center", fontsize=9, color=INK)
        lx += 0.6 + 0.085 * len(lab)
    save(fig, "l3_three_way_timeline.png")


# 9. Merge and filter --------------------------------------------------------
def token_rows(ax, x, y, rows, w=0.95, h=0.42, label=None):
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            if t is None:
                continue
            kind = "pad" if t == "PAD" else "end" if t == "END" else "tok"
            fc = {"pad": AMBER_L, "end": "#b91c1c", "tok": GREY_L}[kind]
            ec = {"pad": AMBER, "end": "#b91c1c", "tok": "#9ca3af"}[kind]
            tc = {"pad": AMBER, "end": "white", "tok": INK}[kind]
            box(ax, x + c * w, y - r * (h + 0.08), w - 0.06, h, t, fc=fc, ec=ec, tc=tc, fs=9, r=0.05)
    if label:
        ax.text(x - 0.15, y + h / 2, label, ha="right", va="center", fontsize=10, color=MUTED, weight="bold")


def merge_diagram():
    fig, ax = canvas(10, 5.6, "Lesson 3 · merge_batches()",
                     "A running batch and a newly prefilled batch have different lengths. Left-pad, then stack.")
    token_rows(ax, 2.4, 3.9, [["The", "quick", "brown", "fox"]], label="running")
    ax.text(1.0, 3.35, "+", fontsize=20, weight="bold", color=INK, ha="center")
    token_rows(ax, 2.4 + 0.95, 2.95, [["PAD", "The", "rain"], ["What", "comes", "up"]], label="new")
    arrow(ax, 4.3, 1.95, 4.3, 1.6, c=INK)
    token_rows(ax, 2.4, 1.1, [["The", "quick", "brown", "fox"], ["PAD", "PAD", "The", "rain"],
                              ["PAD", "What", "comes", "up"]], label="merged")
    notes = ["1. find the longer length (4)", "2. left-pad the shorter batch:",
             "   attention mask → 0", "   KV cache → zeros on the left", "3. concatenate on the batch dim"]
    for i, n in enumerate(notes):
        ax.text(6.6, 3.95 - i * 0.42, n, fontsize=9.5, color=INK)
    save(fig, "l3_merge.png")


def filter_diagram():
    fig, ax = canvas(12, 6.3, "Lesson 3 · filter_batch()",
                     "After each decode step: remove finished rows, then trim padding columns nobody needs.")
    rows = [["The", "quick", "brown", "fox", "jumped", "over", "the", "fence", "END"],
            ["PAD", "PAD", "The", "rain", "in", "Spain", "falls", "on", "the"],
            ["PAD", "What", "comes", "up", "must", "be", "a", "good", "idea"]]
    x = 2.2
    token_rows(ax, x, 4.6, rows, w=1.0, label="before")
    arrow(ax, 6.6, 3.15, 6.6, 2.8, c=INK)
    ax.text(6.8, 2.95, "1. drop row 1 (hit END / max tokens)", fontsize=9.5, color=INK, va="center")
    token_rows(ax, x, 2.3, rows[1:], w=1.0, label="after drop")
    arrow(ax, 6.6, 1.35, 6.6, 1.0, c=INK)
    ax.text(6.8, 1.15, "2. trim 1 column: every row starts with ≥1 PAD", fontsize=9.5, color=INK, va="center")
    token_rows(ax, x + 1.0, 0.5, [r[1:] for r in rows[1:]], w=1.0, label="")
    ax.text(x - 0.15, 0.71, "trimmed", ha="right", va="center", fontsize=10, color=MUTED, weight="bold")
    save(fig, "l3_filter.png")


# 10. vLLM production chapter ------------------------------------------------
def vllm_stack():
    fig, ax = canvas(12, 6.4, "vLLM chapter · What runs where",
                     "One process serves an OpenAI-style API; the engine batches every step on the GPU.")
    # clients
    for i, lab in enumerate(["user 1", "user 2", "...", "user 32"]):
        box(ax, 0.3, 4.3 - i * 0.85, 1.3, 0.6, lab, fc=AMBER_L, ec=AMBER, fs=9.5)
    ax.text(0.95, 0.75, "vllm bench serve\n(closed loop:\nc requests in flight)", ha="center", fontsize=8.5, color=MUTED)
    arrow(ax, 1.7, 3.0, 2.4, 3.0, c=INK)
    # api server
    box(ax, 2.5, 2.2, 2.0, 1.6, "", fc=GREY_L, ec=INK)
    ax.text(3.5, 3.45, "API server", ha="center", fontsize=11, weight="bold", color=INK)
    ax.text(3.5, 2.75, "/v1/completions\ntokenize, stream\ntokens back", ha="center", va="center", fontsize=8.5, color=INK)
    arrow(ax, 4.55, 3.0, 5.15, 3.0, c=INK)
    # engine
    box(ax, 5.2, 0.6, 6.5, 4.6, "", fc="#f9fafb", ec="#d1d5db")
    ax.text(5.4, 4.85, "Engine core", fontsize=11, weight="bold", color=INK)
    box(ax, 5.45, 3.2, 2.9, 1.35, "", fc=VIOLET_L, ec=VIOLET)
    ax.text(6.9, 4.2, "Scheduler", ha="center", fontsize=10.5, weight="bold", color=VIOLET)
    ax.text(6.9, 3.6, "continuous batching\nchunked prefill\nqueue + preemption", ha="center", va="center", fontsize=8.3, color=INK)
    box(ax, 8.6, 3.2, 2.9, 1.35, "", fc=TEAL_L, ec=TEAL)
    ax.text(10.05, 4.2, "Model runner", ha="center", fontsize=10.5, weight="bold", color=TEAL)
    ax.text(10.05, 3.6, "CUDA graphs\nFlashInfer attention\nfp16 matmuls", ha="center", va="center", fontsize=8.3, color=INK)
    arrow(ax, 8.4, 3.85, 8.55, 3.85, c=INK)
    # gpu
    box(ax, 5.45, 0.85, 6.05, 1.95, "", fc="white", ec=INK, lw=1.6)
    ax.text(5.65, 2.45, "Tesla T4 GPU · 15 GiB GDDR6 memory · 320 GB/s", fontsize=9.5, weight="bold", color=INK)
    segs = [("weights\n2.89", 2.89, GREY_L, INK), ("KV cache (PagedAttention blocks)\n8.88 GiB = 332,592 tokens", 8.88, AMBER_L, AMBER),
            ("CG\n0.84", 0.84, VIOLET_L, VIOLET), ("free 15%\n+ other", 2.4, "white", "#d1d5db")]
    x, total = 5.6, sum(sg[1] for sg in segs)
    for lab, gib, fc, ec in segs:
        w = 5.75 * gib / total
        box(ax, x, 1.0, w - 0.03, 1.1, lab, fc=fc, ec=ec, fs=7.8, r=0.04)
        x += w
    save(fig, "vllm_stack.png")


def paged_attention():
    fig, ax = canvas(12.3, 5.7, "vLLM chapter · Hand-built cache vs PagedAttention",
                     "Lessons 1-3 kept one padded tensor per batch. vLLM keeps fixed-size blocks and a block table per request.")
    ax.text(0.3, 4.15, "Lessons 1-3: one rectangle, padded", fontsize=11.5, weight="bold", color=AMBER)
    rows = [7, 3, 5]
    for r, n in enumerate(rows):
        for c in range(8):
            pad = c < 8 - n
            ax.add_patch(plt.Rectangle((0.4 + c * 0.55, 3.4 - r * 0.55), 0.5, 0.45,
                                       fc="white" if pad else TEAL_L, ec=AMBER if pad else TEAL, lw=1))
            if pad:
                ax.text(0.65 + c * 0.55, 3.62 - r * 0.55, "pad", ha="center", va="center", fontsize=7, color=AMBER)
    ax.text(0.4, 1.55, "merge = pad + copy all tensors\nfilter = select + trim + copy\nlongest request sets the width",
            fontsize=9, color=INK, va="top")
    ax.text(5.6, 4.15, "vLLM: blocks of 16 tokens, anywhere in memory", fontsize=11.5, weight="bold", color=TEAL)
    tables = [("req A", [3, 7, 12]), ("req B", [5]), ("req C", [1, 9])]
    cols = [TEAL, VIOLET, AMBER]
    for i, (name, blocks) in enumerate(tables):
        y = 3.4 - i * 0.6
        ax.text(5.6, y + 0.2, name, fontsize=9.5, color=cols[i], weight="bold", va="center")
        for j, b in enumerate(blocks):
            box(ax, 6.3 + j * 0.55, y, 0.48, 0.42, str(b), fc="white", ec=cols[i], fs=8.5, r=0.04)
    ax.text(6.3, 1.45, "block tables", fontsize=8.5, color=MUTED)
    owner = {3: 0, 7: 0, 12: 0, 5: 1, 1: 2, 9: 2}
    for k in range(16):
        x = 8.4 + (k % 4) * 0.82; y = 3.4 - (k // 4) * 0.55
        o = owner.get(k)
        box(ax, x, y, 0.74, 0.45, str(k), fc=[TEAL_L, VIOLET_L, AMBER_L][o] if o is not None else "white",
            ec=cols[o] if o is not None else "#d1d5db", fs=8.5, r=0.04)
    ax.text(8.4, 1.45, "physical KV blocks in GPU memory (free = white)", fontsize=8.5, color=MUTED)
    ax.text(5.6, 0.95, "join = allocate blocks · leave = free blocks · no padding, no copying\n"
            "requests with the same prefix can share blocks (prefix caching)", fontsize=9, color=INK)
    save(fig, "vllm_paged_attention.png")


def request_metrics():
    fig, ax = canvas(12, 4.9, "vLLM chapter · The latency metrics of one request",
                     "Client side view. TTFT = queue + prefill. TPOT = average gap after the first token. ITL = each gap.")
    y = 1.6
    segs = [("queue", 0.9, "#9ca3af"), ("prefill", 0.9, TEAL)] + [("", 0.32, "#14b8a6")] * 12
    x = 1.0
    xs = []
    for lab, w, fc in segs:
        ax.add_patch(plt.Rectangle((x, y), w - 0.04, 0.55, fc=fc, ec="white"))
        if lab:
            ax.text(x + w / 2, y + 0.27, lab, ha="center", va="center", fontsize=9, color="white")
        xs.append(x); x += w
    ax.plot([1.0] * 2, [y - 0.3, y + 1.4], color=AMBER, lw=2)
    ax.text(1.0, y + 1.5, "request sent", ha="center", fontsize=9, color=AMBER)
    first = xs[2]
    ax.annotate("", xy=(first, y + 0.95), xytext=(1.0, y + 0.95), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text((1.0 + first) / 2, y + 1.05, "TTFT", ha="center", fontsize=10.5, weight="bold", color=INK)
    ax.annotate("", xy=(xs[4], y - 0.2), xytext=(xs[3], y - 0.2), arrowprops=dict(arrowstyle="<->", color=VIOLET))
    ax.text((xs[3] + xs[4]) / 2, y - 0.5, "ITL", ha="center", fontsize=9.5, weight="bold", color=VIOLET)
    ax.annotate("", xy=(x, y + 0.95), xytext=(first, y + 0.95), arrowprops=dict(arrowstyle="<->", color=TEAL))
    ax.text((first + x) / 2, y + 1.05, "TPOT = (E2EL − TTFT) / (tokens − 1)", ha="center", fontsize=9.5, color=TEAL, weight="bold")
    ax.annotate("", xy=(x, y - 0.95), xytext=(1.0, y - 0.95), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text((1.0 + x) / 2, y - 1.3, "E2EL (end-to-end latency)", ha="center", fontsize=10, weight="bold", color=INK)
    ax.text(x + 0.2, y + 0.27, "last token", fontsize=9, color=MUTED, va="center")
    save(fig, "vllm_request_metrics.png")


def vllm_results():
    c = [1, 4, 8, 16, 32]
    tput = [53.0, 231.5, 193.6, 656.5, 860.0]
    tpot = [18.0, 16.8, 18.5, 19.9, 30.8]
    ttft = [92.7, 69.5, 363.3, 228.9, 545.6]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.suptitle("vLLM chapter · Qwen2.5-1.5B on a T4: what changes as users are added",
                 x=0.02, ha="left", fontsize=14, weight="bold", color=INK)
    data = [(tput, "output throughput (tok/s)", TEAL, "16x more tokens/s\nfor 32x users"),
            (tpot, "TPOT p50 (ms per token)", VIOLET, "only 1.7x slower\nper token"),
            (ttft, "TTFT p50 (ms)", AMBER, "5.9x longer wait\nfor first token")]
    for a, (y, lab, col, note) in zip(axs, data):
        a.plot(c, y, "-o", color=col, lw=2.2, ms=7)
        a.plot([8], [y[2]], "o", ms=13, mfc="none", mec="#b91c1c", mew=1.6)
        a.set_xscale("log", base=2); a.set_xticks(c); a.set_xticklabels(c)
        a.set_xlabel("concurrent users"); a.set_title(lab, loc="left", fontsize=10.5, color=INK)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.grid(alpha=0.3)
        a.text(0.03, 0.97, note, transform=a.transAxes, va="top", fontsize=9.5, color=INK)
        for xi, yi in zip(c, y):
            a.annotate(f"{yi:g}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=MUTED)
    fig.text(0.02, -0.03, "Red circle = c=8 run with a one-off stall (p99 TTFT 10.8 s). Its median TPOT is normal; rerun it before quoting.",
             fontsize=9, color="#b91c1c")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "vllm_results.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def vllm_queueing():
    fig, ax = canvas(12, 4.7, "vLLM chapter · TTFT under load is mostly queueing",
                     "32 users. Left: default scheduler. Right: --max-num-seqs 8, so only 8 run and 24 wait.")
    def panel(x0, title, running, waiting, ttft, tpot, tput, col):
        ax.text(x0, 3.45, title, fontsize=11.5, weight="bold", color=col)
        for i in range(32):
            r, cc = divmod(i, 8)
            run = i < running
            ax.add_patch(plt.Rectangle((x0 + cc * 0.42, 2.85 - r * 0.42), 0.36, 0.36,
                                       fc=TEAL if run else "#d1d5db", ec="white"))
        ax.text(x0, 1.2, f"TTFT p50  {ttft}", fontsize=11, weight="bold", color=INK)
        ax.text(x0, 0.8, f"TPOT p50  {tpot}", fontsize=11, weight="bold", color=INK)
        ax.text(x0, 0.4, f"throughput  {tput}", fontsize=11, weight="bold", color=INK)
    panel(0.4, "default: all 32 in the batch", 32, 0, "546 ms", "30.8 ms", "860 tok/s", TEAL)
    panel(6.4, "max-num-seqs 8: 8 run, 24 queue", 8, 24, "8,798 ms  (16x)", "20.5 ms  (≈ c=8)", "356 tok/s", AMBER)
    ax.add_patch(plt.Rectangle((4.0, 2.6), 0.3, 0.3, fc=TEAL, ec="white")); ax.text(4.4, 2.75, "running", fontsize=9, va="center")
    ax.add_patch(plt.Rectangle((4.0, 2.15), 0.3, 0.3, fc="#d1d5db", ec="white")); ax.text(4.4, 2.3, "waiting", fontsize=9, va="center")
    save(fig, "vllm_queueing.png")


def journey():
    fig, ax = canvas(14, 4.3, "What we built, chapter by chapter",
                     "Each chapter fixes the waste left by the one before it, then vLLM shows all of it in production.")
    stages = [
        ("Lesson 1", "KV cache", "reuse keys and values\ninstead of recomputing", "1.11 s → 0.48 s\n2.3x faster for 10 tokens", TEAL, TEAL_L),
        ("Lesson 2", "Batching", "many prompts in one\nforward pass", "more tokens/s,\nlonger wait per user", AMBER, AMBER_L),
        ("Lesson 3", "Continuous batching", "requests join and leave\nat every step", "100.6 s → 19.3 s\n5.2x faster, 10.8x lower wait", VIOLET, VIOLET_L),
        ("Production", "vLLM on a T4 GPU", "PagedAttention, CUDA graphs,\nreal load from 1-32 users", "53 → 860 tok/s (16x)\nTPOT only 1.7x slower", INK, GREY_L),
    ]
    w, gap, x = 3.05, 0.35, 0.3
    for k, (tag, name, what, res, ec, fc) in enumerate(stages):
        box(ax, x, 0.25, w, 2.75, fc="white", ec=ec, lw=1.6, r=0.1)
        box(ax, x, 2.2, w, 0.8, fc=fc, ec=ec, lw=1.6, r=0.1)
        ax.text(x + w / 2, 2.8, tag.upper(), fontsize=8, color=ec, ha="center", va="center", weight="bold")
        ax.text(x + w / 2, 2.45, name, fontsize=11.5, color=INK, ha="center", va="center", weight="bold")
        ax.text(x + w / 2, 1.7, what, fontsize=9.5, color=MUTED, ha="center", va="center")
        ax.text(x + w / 2, 0.8, res, fontsize=10, color=ec, ha="center", va="center", weight="bold")
        if k < len(stages) - 1:
            arrow(ax, x + w + 0.03, 1.6, x + w + gap - 0.03, 1.6, c=MUTED)
        x += w + gap
    save(fig, "overview_journey.png")


if __name__ == "__main__":
    autoregressive(); kv_diagram("prefill"); kv_diagram("decode")
    throughput_latency(); padding(); static_vs_continuous(); cb_loop()
    three_way(); merge_diagram(); filter_diagram()
    vllm_stack(); paged_attention(); request_metrics(); vllm_results(); vllm_queueing()
    journey()
    print("done")
