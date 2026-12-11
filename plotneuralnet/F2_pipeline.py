#!/usr/bin/env python
"""
Paper Figure 2 (v12): SNN detection pipeline.
v12 change to v11 (Dario, 2026-12-10: "too many pictures crammed into a small area"): more vertical
space only (no room horizontally): query frame higher above its STFT (rowy 1.85 -> 2.60), templates
frame lower under the query dims label (TMPL_GAP 1.0 -> 1.5), rows further apart (BRANCH_SEP -6.2 ->
-7.6), frame padding 4 -> 6 pt.
v11 change to v10 (Dario's comment, 2026-12-10): the Rockfall templates frame moves from the top
row into the gap between the two STFT rows (BRANCH_SEP -5.5 -> -6.2), with a short straight arrow
down into the template stack like the query's, so the template arrow no longer runs around the
whole drawing. The query frame now
starts at the left edge, level with the "80 Hz" tick. v10 script: F2_pipeline_v10_backup.py.
v8 change to v7 (user, 2026-12-03): the I/2 and I/16 pool captions are nudged (POOL_NUDGE) so
they no longer overlap the first conv block and the Flatten block; the fourth block's "32" moves
a little left to make room for I/16.
v7 change to v6 (user, 2026-12-03): m moves right of the "STFT + norm." label with an arrow from
the label to m, because the normalisation factor is one of the inputs of m.
v6 changes to v5 (user, 2026-12-03, comments on F4_pipeline_v5.png):
  - the Rockfall templates get a frame like the query, both frames have the same height and the
    tags sit level; the stack moves a little left and the query frame starts closer to it, so
    each STFT arrow leaves from the bottom edge of its own frame.
  - the waveform row moves up (rowy) and m with it, so the m line clears the first conv block.
  - more space between the query branch and the template row (BRANCH_SEP), so the legend no
    longer touches the "32" under the first conv block.
  - e_q and its "(48)" move right, away from the Flatten block (EMB_OFF).
v5: F4_pipeline.py (v4) with these changes
(user, 2026-12-03, and Dario's comment on the draft):
  - the waveforms move to the top: the Rockfall templates stack top left, the four query
    examples in one row to its right, framed and separated by "or", so the query reads as ONE
    80 s window that can be any of the classes; arrows bring both down into their STFTs. The
    left waveform column is gone, so the STFTs, conv blocks and head print larger.
  - the template arrow runs down the left of the query STFT and enters the template STFT from
    the left; the template STFT stack now steps up-right (was up-left), so its back panels no
    longer sit under the tick labels.
  - the STFT and waveform panels are the plot areas only (cropped by scripts/fig2_pipeline.py);
    ticks, units and the colour bar labels are TikZ text, so every label has one size.
    The units move into the end ticks (80 Hz, 80 s) instead of [Hz] / [sec] axis labels.
  - "calculated once" becomes "embedding precalculated" (Dario).
  - the legend moves from a stripe under the drawing into the empty space between the conv
    chain and the template row (two columns).
  - all text at one size, \F, set by scripts/fig2_pipeline.py so it prints at 8 pt at 17 cm.
  - m moves right of the query arrow.
The conv chain (block sizes, offsets, captions' layout) is unchanged.
Font size (TeX pt) comes from the environment variable F2_FONT_PT.
"""
import os
import sys
sys.path.append('../')
from pycore.tikzeng import *
from pycore.palette import PALETTE, POOL_OPACITY
from pycore.legend import swatch

FONT_PT = float(os.environ.get("F2_FONT_PT", "8"))


def to_FC(name, s_filer=256, n_filer=64, offset="(0,0,0)", to="(0,0,0)",
          width=1, height=3, depth=25, caption=" ", fill=r"\FcColor"):
    return r"""
\pic[shift={""" + offset + r"""}] at """ + to + r"""
    {Box={
        name=""" + name + r""",
        caption=""" + caption + r""",
        xlabel={{""" + str(n_filer) + r""", }},
        zlabel=""" + str(s_filer) + r""",
        fill=""" + fill + r""",
        height=""" + str(height) + r""",
        width=""" + str(width) + r""",
        depth=""" + str(depth) + r"""
        }
    };
"""


def to_ELU(name, offset="(0,0,0)", to="(0,0,0)", height=12, depth=5):
    return r"""
\pic[shift={""" + offset + r"""}] at """ + to + r"""
    {Box={
        name=""" + name + r""",
        caption=,
        fill=\ConvReluColor,
        height=""" + str(height) + r""",
        width=0.5,
        depth=""" + str(depth) + r"""
        }
    };
"""


BRANCH_SEP = -7.6   # v11: -5.5 -> -6.2, room for the templates frame; v12: -7.6 (more air, Dario)
# plot areas (cropped panels), natural size as in v4: 6.5 cm STFT image x the axes rectangle
PLOT_W, PLOT_H = 4.68, 1.76
CBAR_W, CBAR_GAP = 0.163, 0.20
STACK_D = 0.16                     # stack step (cm), back panels up-right
WQ = 2.60                         # query / template waveform panel width (cm)
WQ_H = WQ * 224 / 893              # cropped waveform aspect
FRAME_PAD = 0.14                   # frames' content starts this far right of the "80 Hz" tick
TMPL_GAP = 1.50                    # template stack top: this far under the query dims label

QUERY_IMG = "img/crop/example_1_stft.png"
QUERY_CBAR = "img/crop/example_1_stft_cbar.png"
TMPL_STFTS = ["img/crop/tmpl_stft_%d.png" % i for i in range(1, 5)]
TMPL_CBAR = "img/crop/tmpl_stft_1_cbar.png"
TMPL_WAVES = ["img/crop/tmpl_wf_green_%d.png" % i for i in range(1, 5)]
EXAMPLES = [("img/crop/example_%d.png" % i, t) for i, t in enumerate(
    ["rockfall, emergent", "rockfall, blocky", "noise", "earthquake"], start=1)]

CONV_OFF = "(0.4,0,0)"
ELU_OFF = "(0.05,0,0)"
POOL_OFF = "(0.05,0,0)"
FLAT_OFF = "(0.4,0,0)"
EMB_OFF = "(0.55,0,0)"
# pool caption nudges per block i: (dx right, extra drop), cm
POOL_NUDGE = {1: (0.12, 0.45), 4: (-0.05, 0.0)}


def head():
    return r"""\RequirePackage{fix-cm}
\documentclass[border=1pt, multi, tikz]{standalone}
\usepackage{import}
\subimport{./layers/}{init}
\usetikzlibrary{positioning, calc, fit}
\usetikzlibrary{3d}
\newcommand{\F}{\fontsize{%.2f}{%.2f}\selectfont}
""" % (FONT_PT, FONT_PT * 1.2)


def tag(at, text, anchor="south west"):
    """Query / Rockfall templates tag (v3 style), at the common text size."""
    return r"""
\node[anchor=%s, inner sep=2pt, text=black, draw=gray!45, line width=0.3pt,
      fill=gray!10, font=\F] at %s {\strut %s};
""" % (anchor, at, text)


def stft_panel(name, imgs, cbar, center, dims):
    """STFT plot area(s) with TikZ axes. imgs[0] is the front panel, centred at `center`;
    the others step up-right behind it. Colour bar right of the deepest (4-panel) stack, so both bars share one column."""
    out = []
    n = len(imgs)
    for k in range(n - 1, -1, -1):
        nm = name if k == 0 else "%s_b%d" % (name, k)
        out.append(r"""
\node[inner sep=0pt, draw=black!70, line width=0.3pt] (%s) at ($%s+(%.2f,%.2f)$) {%%
    \includegraphics[width=%.3fcm,height=%.3fcm]{%s}};
""" % (nm, center, k * STACK_D, k * STACK_D, PLOT_W, PLOT_H, imgs[k]))
    back = name if n == 1 else "%s_b%d" % (name, n - 1)
    # ticks: x 0/40/80 s, y 5/80 Hz
    out.append(r"""
\foreach \fx/\lab in {0/0, 0.5/40, 1/80\,s} {
  \draw[black!70, line width=0.3pt] ($(%(n)s.south west)!\fx!(%(n)s.south east)$) -- ++(0,-0.07)
    node[below, font=\F, inner sep=1.5pt] {\lab};
}
\draw[black!70, line width=0.3pt] (%(n)s.south west) -- ++(-0.07,0) node[left, font=\F, inner sep=1.5pt] {5};
\draw[black!70, line width=0.3pt] (%(n)s.north west) -- ++(-0.07,0) node[left, font=\F, inner sep=1.5pt] (%(n)s_yt) {80\,Hz};
\node[font=\F, anchor=north, inner sep=0pt] (lbl_%(n)s) at ($(%(n)s.south)+(0,-0.48)$) {%(dims)s};
""" % dict(n=name, dims=dims))
    # colour bar, same height as the front panel, level with it
    out.append(r"""
\node[inner sep=0pt, draw=black!70, line width=0.3pt, anchor=west] (%(n)s_cb)
    at ($(%(n)s.east)+(%(g).2f,0)$) {\includegraphics[width=%(w).3fcm,height=%(h).3fcm]{%(c)s}};
\foreach \fy/\lab/\k in {0/0/0, 0.5/0.5/1, 1/1/2} {
  \draw[black!70, line width=0.3pt] ($(%(n)s_cb.south east)!\fy!(%(n)s_cb.north east)$) -- ++(0.06,0)
    node[right, font=\F, inner sep=1.5pt] (%(n)s_cbt\k) {\lab};
}
\coordinate (%(n)s_cbt) at (%(n)s_cbt1.east);
\node[font=\F, rotate=90, anchor=north, inner sep=1pt] at ($(%(n)s_cb.east -| %(n)s_cbt.east)+(0.04,0)$) {norm. ampl.};
""" % dict(n=name, b=back, g=CBAR_GAP + 3 * STACK_D, w=CBAR_W, h=PLOT_H, c=cbar))
    return out


def build_inputs():
    """Top row: the query examples in one framed row, left-aligned with the "80 Hz" tick."""
    e = []
    # query STFT sits at the origin (v4: inpimg_a)
    e.extend(stft_panel("inpimg_a", [QUERY_IMG], QUERY_CBAR, "(0,0)",
                        r"$(97\!\times\!126\!\times\!1)$"))
    e.append(r"""
\coordinate (rowy) at ($(inpimg_a.north)+(0,2.60)$);   %% v12: 1.85 -> 2.60
\coordinate (framex) at ($(inpimg_a_yt.west)+(%.2f,0)$);
""" % FRAME_PAD)

    # query: one window, any of the four classes
    prev = None
    for k, (img, title) in enumerate(EXAMPLES, start=1):
        at = r"(framex |- rowy)" if prev is None else None
        if prev is not None:
            e.append(r"""
\node[font=\F\itshape, anchor=west, inner sep=0pt] (or%d) at ($(%s.east)+(0.15,0)$) {or};
""" % (k, prev))
            at = r"($(or%d.east |- %s.south)+(0.15,0)$)" % (k, prev)
        e.append(r"""
\node[inner sep=0pt, anchor=south west] (ex%d) at %s {%%
    \includegraphics[width=%.3fcm,height=%.3fcm]{%s}};
\node[font=\F, anchor=south, inner sep=0pt] (ext%d) at ($(ex%d.north)+(0,0.08)$) {\strut %s};
""" % (k, at, WQ, WQ_H, img, k, k, title))
        prev = "ex%d" % k
    # frame as tall as the template stack, so both frames have one height
    e.append(r"""
\node[fit={(ex1)(ex4)(ext1)(ext4)($(ex1.south west)+(0,%(ht).3f)$)}, inner sep=6pt, draw=gray!45,
      line width=0.3pt, rounded corners=2pt] (wf_q) {};
\coordinate (hq) at ($(ext1.north)-(ex1.south)$);
""" % dict(ht=WQ_H + (len(TMPL_WAVES) - 1) * STACK_D))
    e.append(tag("($(wf_q.north west)+(0,0.04)$)", r"Query (80\,s window)"))

    # arrows into the STFTs
    e.append(r"""
\draw[->, >=stealth, thin, black!70] (wf_q.south -| inpimg_a.north) -- (inpimg_a.north)
    node[pos=0.5, right, font=\F, align=left, inner sep=3pt] (stftlbl) {STFT + norm.};
""")
    return e


def build_query_branch():
    elems = []
    sfx = "a"
    inpimg = "inpimg_" + sfx
    flat = "flat_" + sfx
    emb = "emb_" + sfx
    astar = "astar_" + sfx

    elems.append(r"""
\node[draw=gray!50, fill=white, rounded corners=2pt, font=\F, inner sep=2pt]
    (""" + astar + r""") at ($(stftlbl.east)+(0.75,0)$) {$\mathbf{m}$};
\draw[->, thin, >=stealth, gray!60] (stftlbl.east) -- (""" + astar + r""".west);
""")
    prev = inpimg
    prev_is_img = True

    block_dims = [(12, 5), (6, 2.5), (3, 1.25), (1.5, 0.625)]
    for i, (h, d) in enumerate(block_dims, start=1):
        cn = "c%d_%s" % (i, sfx)
        en = "elu%d_%s" % (i, sfx)
        pn = "p%d_%s" % (i, sfx)
        pool_factor = 2 ** i
        dx, ddrop = POOL_NUDGE.get(i, (0.0, 0.0))
        pool_drop = 0.05 * h + 0.30 + ddrop
        # signed horizontal shift before the text (negative = left)
        pad_l = r"\hspace*{%.2fcm}" % (2 * dx) if dx else ""
        pool_caption = (r"\raisebox{-" + "%.2f" % pool_drop + r"cm}{" + pad_l
                        + r"\F\mdseries $I/" + str(pool_factor) + r"$}")
        conv_to = ("($(%s_cb.east -| %s_cbt.east)+(0.75,0)$)" % (prev, prev)) if prev_is_img else "(%s-east)" % prev
        elems.append(to_Conv(cn, "", "", CONV_OFF, conv_to, width=2.0, height=h, depth=d,
                             caption=(r"\shortstack{\F\hspace*{-0.22cm}32}" if i == 4
                                      else r"\shortstack{\F 32}")))
        elems.append(to_ELU(en, ELU_OFF, "(%s-east)" % cn, height=h, depth=d))
        elems.append(to_Pool(pn, POOL_OFF, "(%s-east)" % en, width=0.8, height=h / 2,
                             depth=d / 2, opacity=POOL_OPACITY, caption=pool_caption))
        if prev_is_img:
            elems.append(r"""
\draw [connection] (%s_cb.east -| %s_cbt.east) ++(0.45,0) -- node {\midarrow} (%s-west);
""" % (prev, prev, cn))
        else:
            elems.append(to_connection(prev, cn))
        elems.append(to_connection(cn, en))
        elems.append(to_connection(en, pn))
        prev = pn
        prev_is_img = False

    elems.append(to_FC(flat, "", "", FLAT_OFF, "(%s-east)" % prev, width=1.5, height=10, depth=1,
                       caption=r"\shortstack{\F \\\F (1347)}", fill=r"\FcColor"))
    elems.append(to_connection(prev, flat))
    elems.append(r"""
\draw[->, thin, >=stealth, gray!60] (""" + astar + r""".east) -| (""" + flat + r"""-north);
""")
    elems.append(to_FC(emb, "", "", EMB_OFF, "(%s-east)" % flat, width=1.0, height=4, depth=1,
                       caption=r"\shortstack{\F \\\F $\mathbf{e}_{q}$\\\F (48)}",
                       fill=r"\EmbColor"))
    elems.append(to_connection(flat, emb))
    return elems


def build_template_row():
    elems = []
    elems.extend(stft_panel("int", TMPL_STFTS, TMPL_CBAR, "(0,%.2f)" % BRANCH_SEP,
                            r"$(97\!\times\!126\!\times\!M)$"))
    # v11: the Rockfall templates frame is centred over its arrow, in the query arrow column; was: sit under their STFT stack (Dario), stack top TMPL_GAP below
    # the dims label; back panels step up-right as in the STFT stack
    n = len(TMPL_WAVES)
    elems.append(r"""
\coordinate (trow) at ($(inpimg_a.north |- lbl_inpimg_a.south)+(-%.3f,-%.2f)$);
""" % ((WQ + (n - 1) * STACK_D) / 2, TMPL_GAP))
    for k in range(n - 1, -1, -1):
        nm = "intw" if k == 0 else "intw_b%d" % k
        elems.append(r"""
\node[inner sep=0pt, anchor=north west] (%s) at ($(trow)+(%.2f,%.2f)$) {%%
    \includegraphics[width=%.3fcm,height=%.3fcm]{%s}};
""" % (nm, k * STACK_D, -(n - 1 - k) * STACK_D, WQ, WQ_H, TMPL_WAVES[k]))
    elems.append(r"""
\node[fit={(intw)(intw_b%(b)d)($(intw.south west)+(hq)$)}, inner sep=6pt, draw=gray!45,
      line width=0.3pt, rounded corners=2pt] (wf_t) {};
""" % dict(b=n - 1))
    elems.append(tag("($(wf_t.north west)+(0,0.04)$)", "Rockfall templates"))
    # straight down into the stack, in the query arrow's column, label right as for the query
    elems.append(r"""
\draw[->, >=stealth, thin, black!70] (inpimg_a.north |- wf_t.south) -- (inpimg_a.north |- int_b3.north)
    node[pos=0.5, right, font=\F, align=left, inner sep=3pt] {STFT + norm.};
""")
    elems.append(to_FC("tb", "", "", "(0,%.2f,0)" % BRANCH_SEP, "(emb_a-west)",
                       width=1.2, height=4, depth=8,
                       caption=r"\shortstack{\F $\mathbf{T}$\\\F ($M\times48$)}",
                       fill=r"\TemplateColor"))
    elems.append(r"""
\draw[dashed, thin, ->, >=stealth, gray!70] (int_cb.east -| int_cbt.east) ++(0.45,0) -- node[midway, above,
      font=\F, align=center, inner sep=1pt, yshift=2pt, text=black]
      {embedding precalculated} (tb-west);
""")
    return elems


def build_head():
    elems = []
    elems.append(to_FC("match", "", "", "(2.0,%.1f,0)" % (BRANCH_SEP / 2.0), "(emb_a-east)",
                       width=1.5, height=3, depth=1,
                       caption=r"\shortstack{\F \\\F (M)}", fill=r"\SumColor"))
    elems.append(to_connection("emb_a", "match"))
    elems.append(r"""
\draw [connection] (tb-east) -- node {\midarrow} (match-west);
""")
    elems.append(to_SoftMax("score", "", "(0.8,0,0)", "(match-east)", width=1, height=2, depth=1,
                            opacity=0.8,
                            caption=r"\shortstack{\F \\\F\mdseries $s \in [0,1]$\\\F (1)}"))
    elems.append(to_connection("match", "score"))
    return elems


LEGEND_ENTRIES = [
    (swatch(r"\ConvColor"), r"Conv2D ($3\times3$)"),
    (swatch(r"\FcColor"), r"Flatten ($+\,\mathbf{m}$)"),
    (swatch(r"\ConvReluColor"), r"ELU activation"),
    (swatch(r"\EmbColor"), r"Dense (linear)"),
    (swatch(r"\PoolColor", POOL_OPACITY), r"MaxPool ($2\times2$)"),
    (swatch(r"\TemplateColor"), r"Template bank"),
    (swatch(r"\SumColor"), r"Angular distance"),
    (swatch(r"\SoftmaxColor", 0.8), r"Similarity score"),
]


def legend():
    """Two-column legend in the gap between the conv chain and the template row."""
    rows = []
    for i in range(0, len(LEGEND_ENTRIES), 2):
        (s1, t1), (s2, t2) = LEGEND_ENTRIES[i:i + 2]
        rows.append("%s & %s & %s & %s" % (s1, t1, s2, t2))
    body = " \\\\[1.5pt]\n    ".join(rows)
    return r"""
\coordinate (leg_x) at ($(int_cbt.east)!0.5!(tb-west)$);
\node[anchor=south, inner sep=3pt, font=\F, draw=black!15, fill=black!3, rounded corners=1.3pt]
  (legend) at ($(leg_x |- int_b3.north)+(LEGX,LEGY)$) {
  \begin{tabular}{@{}c@{\;}l@{\hspace{1.2em}}c@{\;}l@{}}
    """ + body + r"""
  \end{tabular}
};
"""


arch = [
    head(),
    to_cor(),
    PALETTE,
    to_begin(),
    r"""\def\midarrow{}
\tikzstyle{connection}=[thin, ->, >=stealth, draw=\edgecolor, opacity=0.7,
    every node/.style={sloped,allow upside down}]
""",
    *build_inputs(),
    *build_query_branch(),
    *build_template_row(),
    *build_head(),
    r"""
\path ($(score-east)+(0.9,0)$);   % room for the score caption
""",
    legend().replace("LEGX", os.environ.get("F2_LEGX", "0")).replace("LEGY", os.environ.get("F2_LEGY", "0.75")),
    to_end(),
]


def main():
    with open("F2_pipeline.tex", "w") as f:
        f.write("".join(arch))


if __name__ == "__main__":
    main()
