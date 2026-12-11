"""Shared colour overrides for the thesis network diagrams.

PlotNeuralNet's stock palette has two problems for print: \\FcColor (Flatten)
and \\FcReluColor (Dense) are nearly the same purple, so the embedding does not
read as its own step; and \\SumColor is a saturated green that a deutan viewer
sees as roughly the same mustard as the orange conv/pool blocks.

Overrides below, applied after to_cor() in every figure:
  \\EmbColor       teal -- the embedding gets a hue of its own
  \\ConvReluColor  darker amber -- the ELU band no longer reads as an artefact
  \\SumColor       neutral grey -- the distance is a parameter-free operation
  \\TemplateColor  slate blue-grey -- the offline template bank
Pool blocks are drawn at opacity 0.7 (was 0.5) so the pink does not converge on
the conv orange under red-green deficiency.

The resulting hues separate along the blue-yellow axis and in lightness, which
is what survives both deutan/protan simulation and greyscale printing.
"""

POOL_OPACITY = 0.7
# Box.sty's own default, i.e. what tikzeng's to_Conv() draws with. The FM figure
# builds its conv blocks through to_Box(), which defaults to a solid fill, so it
# has to pass this explicitly or its Conv1D blocks come out darker than the
# Conv2D blocks of the SNN figures.
CONV_OPACITY = 0.4

PALETTE = r"""
\def\TemplateColor{rgb:blue,2;black,3;white,4}
\def\EmbColor{rgb:green,3;blue,3;black,1;white,1}
\def\ConvReluColor{rgb:yellow,4;red,6;white,2}
\def\SumColor{rgb:black,3;white,7}
"""
