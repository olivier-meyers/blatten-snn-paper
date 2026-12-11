"""Shared horizontal legend stripe for the thesis network diagrams.

A boxed, right-hand legend column competes with the diagram and forces the
figure to be set narrower on the page. Instead every figure closes with the
same stripe: `cols` (swatch, label) pairs per row, centred under the drawing,
anchored to the picture's own bounding box so it needs no manual coordinates.
"""


def swatch(fill, opacity=None):
    """Filled colour patch matching the block style used in the diagrams."""
    op = "" if opacity is None else ", fill opacity=%s" % opacity
    return (r"\tikz\draw[draw=black!30, fill=" + fill + op
            + r"] (0,0) rectangle (0.29cm,0.16cm);")


DASH = r"\tikz\draw[dashed, thin, gray!70] (0,0.08) -- (0.29cm,0.08);"


def legend_stripe(entries, cols=4, gap=0.46):
    """Return the TikZ node for a horizontal legend stripe.

    entries : list of (swatch-tex, label-tex)
    cols    : (swatch, label) pairs per row
    gap     : vertical gap in cm between the drawing and the stripe
    """
    colspec = ("@{}" + r"c@{\;}l@{\hspace{1.6em}}" * (cols - 1)
               + r"c@{\;}l@{}")
    rows = []
    for i in range(0, len(entries), cols):
        chunk = list(entries[i:i + cols])
        chunk += [("", "")] * (cols - len(chunk))
        rows.append(" & ".join("%s & %s" % (s, t) for s, t in chunk))
    body = " \\\\[2.5pt]\n    ".join(rows)
    return r"""
\node[anchor=north, inner sep=4.25pt, font=\fontsize{6.8}{8.2}\selectfont,
      draw=black!15, fill=black!3, rounded corners=1.3pt]
  at ($(current bounding box.south)+(0,-""" + str(gap) + r""")$) {
  \begin{tabular}{""" + colspec + r"""}
    """ + body + r"""
  \end{tabular}
};
"""
