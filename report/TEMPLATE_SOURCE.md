# NeurIPS 2026 LaTeX style

Pinned source: the official NeurIPS 2026 author kit,
`Formatting_Instructions_For_NeurIPS_2026.zip`, fetched from
<https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip>
(files dated 2026-06-23 in the archive).

`neurips_2026.sty` in this directory is an unmodified copy of the kit file.
It sits beside `main.tex`, so the report builds with plain `pdflatex` + `bibtex`
and no TeX search-path settings.

- `neurips_2026.sty` (SHA-256 `c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a`)

`main.tex` loads it with the `preprint` option. That option keeps the course
author line visible and sets the first-page footer to “Preprint.” It does not
anonymize the report, and it does not claim that the report was submitted to or
accepted at NeurIPS. The style file is not modified.

The kit’s `neurips_2026.tex` is the formatting guide. This report follows that
guide’s geometry (US Letter, 5.5 in by 9 in text block, 10 pt Times), heading
style, and natbib citations (`plainnat`). The course requirement in
`docs/PROJECT_PLAN.md` is a NeurIPS 2026 report of at least four body pages
excluding references. It does not impose the conference’s nine-page cap, the
anonymous-submission footer, or the NeurIPS paper checklist.
