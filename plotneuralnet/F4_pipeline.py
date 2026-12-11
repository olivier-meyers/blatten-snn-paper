#!/usr/bin/env python
"""
BlattenRockfallNet -- SNN continuous-detection (inference) diagram.

Companion to snn_arch.py: the query branch is IDENTICAL to one siamese
branch; the second branch is replaced by the pre-computed template bank.
Code-verified against core/detect.py (2026-07-11):
    - sliding 80 s window, 60 s step, amplitude gate
    - query -> feature extractor -> 48-d embedding, L2-normalised
    - M catalogue TP crops embedded ONCE (offline) by the same extractor -> T
    - d_i = arccos(e_q . t_i)/pi ;  s = median_i(1 - d_i) in [0,1]

Paper Figure 4: the thesis snn_infer_stack.py (thesis_original/) with these changes:
image paths point at img/ instead of ../figures/; the single query crop is replaced by
the four example windows of thesis Fig 9, stacked in its place and drawn like the
template panels; the query STFT is that of the first window (emergent rockfall); the
template row is moved down (BRANCH_SEP -4.8, thesis -4) to make room; the "query" and
"rockfall templates" tags share one x and one height.
Built by scripts/fig4_pipeline.py, which also draws img/example_1..4.png and
img/example_1_stft.png.
"""
import sys
from pathlib import Path
sys.path.append('../')
from pycore.tikzeng import *
from pycore.palette import PALETTE, POOL_OPACITY
from pycore.legend import legend_stripe, swatch

def to_input_front(pathfile, to="(0,0,0)", width=8, height=8, name="temp"):
    return r"""
\node[inner sep=0pt] (""" + name + """) at """ + to + r""" {%
    \includegraphics[width=""" + str(width) + r"""cm,height=""" + str(height) + r"""cm,keepaspectratio]{""" + pathfile + r"""}
};
"""


def to_input_at(pathfile, at, anchor="east", width=8, height=8, name="temp"):
    """Image node placed relative to an existing coordinate, with an anchor."""
    return r"""
\node[inner sep=0pt, anchor=""" + anchor + r"""] (""" + name + r""") at """ + at + r""" {%
    \includegraphics[width=""" + str(width) + r"""cm,height=""" + str(height) + r"""cm,keepaspectratio]{""" + pathfile + r"""}
};
"""


def to_img_stack(paths, at, anchor="east", width=8, height=8, name="stk",
                 dx=-0.16, dy=0.16):
    """Images stacked behind each other (back → front), Dahmen-style.

    The FRONT image carries the plain `name`, so it can be used as a node
    anchor for connections; the ones behind are name_b1, name_b2, ...
    """
    out = []
    n = len(paths)
    inner = at[2:-2] if at.startswith("($") else at   # strip the calc wrapper
    # draw back-to-front so the first path ends up on top
    for k in range(n - 1, -1, -1):
        nm = name if k == 0 else "%s_b%d" % (name, k)
        shift = "($" + inner + "+(%.2f,%.2f)$)" % (k * dx, k * dy)
        out.append(r"""
\node[inner sep=0pt, anchor=""" + anchor + r"""] (""" + nm + r""") at """ + shift + r""" {%
    \includegraphics[width=""" + str(width) + r"""cm,height=""" + str(height) + r"""cm,keepaspectratio]{""" + paths[k] + r"""}
};
""")
    return out


# ── to_FC is absent from this version of tikzeng; define it here ──────────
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
    """Thin ELU activation layer (ConvReluColor band)."""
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


# Step colours: see pycore/palette.py (shared with fm_infer_stack.py)
EXTRA_COLORS = PALETTE


# ── Layout constants (identical to snn_arch.py) ───────────────────────────
BRANCH_SEP = -4.8   # query branch at y=0, template bank row at y=BRANCH_SEP (thesis: -4)

# Paper: the query STFT is that of the first example window (emergent rockfall),
# drawn with the template STFTs' geometry (scripts/fig4_pipeline.py)
INPUT_IMG_QUERY = "img/example_1_stft.png"
# the M template crops, drawn as stacks (front → back)
TMPL_WAVES = ["img/tmpl_wf_green_%d.png" % i for i in range(1, 5)]   # paper v4: rockfall green
TMPL_STFTS = ["img/tmpl_stft_%d.png" % i for i in range(1, 5)]
# Paper: the single query crop is replaced by the four example windows of
# thesis Fig 9 (drawn by scripts/fig4_pipeline.py like the template panels),
# stacked in its place
EXAMPLES = [("img/example_%d.png" % i, t) for i, t in enumerate(
    ["rockfall, emergent", "rockfall, blocky", "noise", "earthquake"], start=1)]
EX_PITCH_CM = 1.25   # vertical distance between example panels
TRACE_X0 = 0.13      # traces start 13 % into a waveform panel (axes rectangle)
INPUT_IMG_W_CM = 2.6
INPUT_IMG_H_CM = 2.4
WAVE_IMG_W_CM = 4.0
WAVE_IMG_H_CM = 2.6
WAVE_GAP_CM = 1.5   # horizontal gap between waveform and STFT

CONV_OFF = "(0.4,0,0)"
ELU_OFF  = "(0.05,0,0)"
POOL_OFF = "(0.05,0,0)"
FLAT_OFF = "(0.4,0,0)"
EMB_OFF  = "(0.2,0,0)"


def to_wave_label(at: str, text: str):
    """Tag (Query / Rockfall templates); the strut gives every tag one height.
    Paper v3: small light box in the text font (v2: 12 pt bold sans on solid grey)."""
    return r"""
\node[anchor=south west, inner sep=2pt, text=black, draw=gray!45, line width=0.3pt,
      fill=gray!10, font=\footnotesize]
    at """ + at + r""" {\strut """ + text + r"""};
"""


def to_connection_img(of_node: str, to_box: str):
    """Connection from a normal TikZ node (e.g., image) to a Box pic."""
    return r"""
\draw [connection]  (""" + of_node + r""".east) -- node {\midarrow} (""" + to_box + r"""-west);
"""


def build_query_branch():
    """The query feature extractor -- identical to snn_arch branch A."""
    elems = []
    sfx = "a"
    inpimg = "inpimg_" + sfx
    flat = "flat_" + sfx
    emb  = "emb_"  + sfx
    astar = "astar_" + sfx
    y0 = 0

    elems.append(to_input_front(
        INPUT_IMG_QUERY,
        to="(0,%d,0)" % y0,
        width=INPUT_IMG_W_CM*2.5,
        height=INPUT_IMG_H_CM*2.5,
        name=inpimg,
    ))
    elems.append(r"""
\node[font=\scriptsize, align=center]
    (lbl_""" + inpimg + r""") at ($(""" + inpimg + r""".south)+(0,-0.10)$)
    {""" + r"""\\{\tiny $(97\!\times\!126\!\times\!1)$}};
""")

    # example query crops (thesis Fig 9), stacked left of the STFT; wf_q is the
    # box around them, so the template row and the labels keep their anchors
    n = len(EXAMPLES)
    elems.append(r"""\usetikzlibrary{fit, decorations.pathreplacing}
\coordinate (wfq_e) at ($(%s.west)+(-%.1f,0)$);
""" % (inpimg, WAVE_GAP_CM))
    for k, (img, title) in enumerate(EXAMPLES, start=1):
        elems.append(r"""
\node[inner sep=0pt, anchor=east] (ex%d) at ($(wfq_e)+(0,%.3f)$) {%%
    \includegraphics[width=%.1fcm]{%s}
};
\node[anchor=south west, inner sep=0pt, font=\scriptsize] at ($(ex%d.north west)+(%.2f,0.02)$) {%s};
""" % (k, ((n + 1) / 2.0 - k) * EX_PITCH_CM, WAVE_IMG_W_CM, img, k, TRACE_X0 * WAVE_IMG_W_CM, title))
    elems.append(r"""
\node[fit=(ex1)(ex%d), inner sep=0pt] (wf_q) {};
""" % n)
    elems.append(r"""
\node[font=\scriptsize, align=center] (lbl_wf_q)
    at ($(wf_q.south)+(0,-0.10)$)
    {{\tiny 80\,s window}};
""")
    # tag left-aligned with the trace starts; the template tag uses the same x
    elems.append(to_wave_label("($(wf_q.north west)+(%.2f,0.35)$)" % (TRACE_X0 * WAVE_IMG_W_CM), "Query"))
    # brace just right of the trace ends (the panels' right margin is 15 % of their width)
    bx = -0.15 * WAVE_IMG_W_CM + 0.10
    elems.append(r"""
\draw[decorate, decoration={brace, amplitude=4pt}, thin, black!70]
    ($(wf_q.north east)+(%.2f,0)$) -- ($(wf_q.south east)+(%.2f,0)$)
    coordinate[midway, xshift=6pt] (wfq_brace);
""" % (bx, bx))
    elems.append(r"""
\draw[->, >=stealth, thin, black!70] (wfq_brace) --
    node[midway, above, font=\tiny, align=center, inner sep=1.5pt] {STFT\\+ norm.}
    (""" + inpimg + r""".west);
""")

    elems.append(r"""
\node[draw=gray!50, fill=white, rounded corners=2pt,
      font=\scriptsize\itshape, inner sep=2pt]
    (""" + astar + r""") at ($(""" + inpimg + r""".north)+(0,0.70)$) {$\mathbf{m}$};
""")
    prev = inpimg
    prev_is_img = True

    # 4 × [Conv2D(32, 3×3) → ELU → MaxPool(2×2) + Dropout]
    block_dims = [(12, 5), (6, 2.5), (3, 1.25), (1.5, 0.625)]
    for i, (h, d) in enumerate(block_dims, start=1):
        cn = "c%d_%s"   % (i, sfx)
        en = "elu%d_%s" % (i, sfx)
        pn = "p%d_%s"   % (i, sfx)

        pool_factor = 2 ** i
        # The Box.sty caption hangs 10 pt under each block's OWN bottom edge,
        # so the pool caption (half-height block) would otherwise land level
        # with the conv caption beside it. Drop it by the height difference
        # plus a line: channels on the upper row, length on the lower one.
        pool_drop = 0.05 * h + 0.30   # cm
        pool_caption = (r"\raisebox{-" + "%.2f" % pool_drop
                        + r"cm}{\tiny $I/" + str(pool_factor) + r"$}")

        conv_to = "(%s.east)" % prev if prev_is_img else "(%s-east)" % prev

        elems.append(to_Conv(
            cn, "", "",
            CONV_OFF, conv_to,
            width=2.0, height=h, depth=d,
            caption=r"\shortstack{\scriptsize 32}"
        ))
        elems.append(to_ELU(en, ELU_OFF, "(%s-east)" % cn, height=h, depth=d))
        elems.append(to_Pool(
            pn, POOL_OFF, "(%s-east)" % en,
            width=0.8, height=h / 2, depth=d / 2,
            opacity=POOL_OPACITY, caption=pool_caption
        ))

        if prev_is_img:
            elems.append(to_connection_img(prev, cn))
        else:
            elems.append(to_connection(prev, cn))
        elems.append(to_connection(cn,   en))
        elems.append(to_connection(en,   pn))
        prev = pn
        prev_is_img = False

    # Flatten (1344) + concat m (3) → 1347-d vector
    elems.append(to_FC(
        flat, "", "",
        FLAT_OFF, "(%s-east)" % prev,
        width=1.5, height=10, depth=1,
        caption=r"\shortstack{\scriptsize \\\tiny (1347)\\\tiny}",
        fill=r"\FcColor"
    ))
    elems.append(to_connection(prev, flat))

    elems.append(r"""
\draw[->, thin, >=stealth, gray!60] (""" + astar + r""".east) -| (""" + flat + r"""-north);
""")

    # Dense(48, linear) → 48-d query embedding e_q
    elems.append(to_FC(
        emb, "", "",
        EMB_OFF, "(%s-east)" % flat,
        width=1.0, height=4, depth=1,
        caption=r"\shortstack{\scriptsize \\$\mathbf{e}_{q}$\\\tiny (48)}",
        fill=r"\EmbColor"
    ))
    elems.append(to_connection(flat, emb))

    return elems


# ── Template bank row: M TP crops embedded once (offline) by the same ──────
# trained extractor -> bank T (M x 48). No second extractor is run online.
def build_template_row():
    elems = []
    # template waveforms: stacked crops, SAME column and size as the query waveforms
    elems.extend(to_img_stack(
        TMPL_WAVES,
        at="($(wf_q.east)+(0,%.2f)$)" % BRANCH_SEP,
        anchor="east",
        width=WAVE_IMG_W_CM, height=WAVE_IMG_H_CM, name="intw"))
    # above the back panel of the stack, at the query tag's x
    elems.append(to_wave_label("($(wf_q.west |- intw_b%d.north)+(%.2f,0.05)$)"
                               % (len(TMPL_WAVES) - 1, TRACE_X0 * WAVE_IMG_W_CM), "Rockfall templates"))

    # their STFTs: stacked, SAME column and size as the query STFT
    elems.extend(to_img_stack(
        TMPL_STFTS,
        at="($(inpimg_a.center)+(0,%.2f)$)" % BRANCH_SEP,
        anchor="center",
        width=INPUT_IMG_W_CM*2.5, height=INPUT_IMG_H_CM*2.5, name="int"))
    elems.append(r"""
\node[font=\scriptsize, align=center] (lbl_int)
    at ($(int.south)+(0,-0.10)$)
    {\\{\tiny $(97\!\times\!126\!\times\!M)$}};
""")
    elems.append(r"""
\draw[->, >=stealth, thin, black!70] (wfq_brace |- intw.east) --
    node[midway, above, font=\tiny, align=center, inner sep=1.5pt] {STFT\\+ norm.}
    (int.west);
""")

    # bank of template embeddings (deep stack = M rows)
    elems.append(to_FC("tb", "", "", "(0,%.2f,0)" % BRANCH_SEP, "(emb_a-west)",
                       width=1.2, height=4, depth=8,
                       caption=r"\shortstack{$\mathbf{T}$\\\tiny ($M\times48$)}",
                       fill=r"\TemplateColor"))
    # dashed = offline, one-off embedding by the SAME trained extractor
    elems.append(r"""
\draw[dashed, thin, ->, >=stealth, gray!70] (int.east) -- node[midway, above,
      font=\tiny, align=center, inner sep=1pt, yshift=3pt, text=black]
      {calculated once} (tb-west);
""")
    return elems


# ── Angular-distance template-matching head ───────────────────────────────
def build_head():
    elems = []
    elems.append(to_FC(
        "match", "", "", "(2.0,%.1f,0)" % (BRANCH_SEP / 2.0), "(emb_a-east)",
        width=1.5, height=3, depth=1,
        caption=r"\shortstack{\scriptsize \\\tiny (M)}",
        fill=r"\SumColor"))
    elems.append(to_connection("emb_a", "match"))
    elems.append(r"""
\draw [connection] (tb-east) -- node {\midarrow} (match-west);
""")
    elems.append(to_SoftMax(
        "score", "",
        "(0.8,0,0)", "(match-east)",
        width=1, height=2, depth=1,
        opacity=0.8, caption=r"\shortstack{\scriptsize \\\tiny $s \in [0,1]$\\\tiny (1)}"))
    elems.append(to_connection("match", "score"))
    # maths (d_i, s) lives in the text: Eq. angular_distance / Eq. detection_score
    return elems


# ── Legend: one horizontal stripe under the drawing ────────────────────────
LEGEND = legend_stripe([
    (swatch(r"\ConvColor"),          r"Conv2D ($3\times3$)"),
    (swatch(r"\ConvReluColor"),      r"ELU activation"),
    (swatch(r"\PoolColor", POOL_OPACITY),     r"MaxPool ($2\times2$)"),
    (swatch(r"\FcColor"),            r"Flatten ($+\,\mathbf{meta}$)"),
    (swatch(r"\EmbColor"),        r"Dense (linear)"),
    (swatch(r"\TemplateColor"),      r"Template bank"),
    (swatch(r"\SumColor"),           r"Angular distance"),
    (swatch(r"\SoftmaxColor", 0.8),  r"Similarity score"),
], cols=4)


arch = [
    to_head('.'),
    to_cor(),
    EXTRA_COLORS,
    to_begin(),

    r"""\usetikzlibrary{calc}
""",

    # Slim arrows: remove mid-blob, use small end arrowhead only
    r"""\def\midarrow{}
\tikzstyle{connection}=[thin, ->, >=stealth, draw=\edgecolor, opacity=0.7,
    every node/.style={sloped,allow upside down}]
""",

    *build_query_branch(),
    *build_template_row(),
    *build_head(),
    LEGEND,

    to_end()
]


def main():
    namefile = str(sys.argv[0]).split('.')[0]
    to_generate(arch, namefile + ".tex")


if __name__ == "__main__":
    main()
