"""Relightable materials for a bound splat head.

The trained head stores one color per splat with the studio light painted in.
This package replaces that color by a material and an explicit light, shaded and
blended in linear light. Geometry, opacity and binding stay as they were trained.

Written from published equations: Walter et al. 2007 (GGX), Heitz 2014 (Smith
masking), Schlick 1994, Marschner et al. 2003 and Kajiya and Kay 1989 (hair),
Jensen et al. 2001 (scattering lengths of skin), Kim and Neumann 2001 (opacity
slices for hair shadow). The papers on relightable splat heads (arXiv:2312.03704,
arXiv:2410.24223, arXiv:2506.06271) informed the split into channels. No code of
theirs was used.
"""
