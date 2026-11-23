# One-off: insert report figures into main.tex (idempotent-ish; run once).
from pathlib import Path

p = str(Path(__file__).resolve().parents[1] / "report" / "main.tex")
s = open(p, encoding="utf-8").read()
BS = chr(92)  # backslash


def L(x):  # convert \n and \\ markers for readability
    return x.replace("|N|", "\n").replace("|B|", BS)


s = s.replace(r"\usepackage{graphicx}",
              L(r"\usepackage{graphicx}|N||B|graphicspath{{figs/}}"))

anchor = L("regions.|N||N||B|paragraph{The value of attention selection decays with OCR density.}")
s = s.replace(anchor, L(r"""regions.|N||N||B|begin{figure}[t]|N||B|centering|N||B|includegraphics[width=0.62|B|linewidth]{fig_categories.png}|N||B|caption{OCRBench per-category scores (vanilla / attention-70|B|% / learned-70|B|%).|N|Uniform-pruning losses concentrate in Key Information Extraction and document-oriented|N|VQA; the necessity-distilled selector wins most of that back.}|N||B|label{fig:cats}|N||B|end{figure}|N||N||B|paragraph{The value of attention selection decays with OCR density.}"""))

anchor2 = L("the same concentration pattern at finer grain.|N||N||B|paragraph{At 50|B|% budget, allocation stops mattering.}")
s = s.replace(anchor2, L(r"""the same concentration pattern at finer grain.|N||N||B|begin{figure}[t]|N||B|centering|N||B|includegraphics[width=0.6|B|linewidth]{fig_recovery.png}|N||B|caption{Fraction of the random-pruning loss recovered over the |B|emph{matched random|N|control}, by benchmark and system. One variable---task OCR density---orders every result,|N|positive or negative.}|N||B|label{fig:recovery}|N||B|end{figure}|N||N||B|paragraph{At 50|B|% budget, allocation stops mattering.}"""))

anchor3 = L("the information is destroyed, not displaced.|N||N||B|section{Analysis: A Granularity Duality}")
s = s.replace(anchor3, L(r"""the information is destroyed, not displaced.|N||N||B|begin{figure}[t]|N||B|centering|N||B|includegraphics[width=0.58|B|linewidth]{fig_budget.png}|N||B|caption{OCRBench vs.|B| token budget. At every budget the best selector still trails|N|vanilla; learned selection extends the frontier only while budget is sufficient|N|(733 at 70|B|%, collapse to 632 at 50|B|%).}|N||B|label{fig:budget}|N||B|end{figure}|N||N||B|section{Analysis: A Granularity Duality}"""))

anchor4 = L("contain no spatial map of|N|where the budget should go.")
s = s.replace(anchor4, L(r"""contain no spatial map of|N|where the budget should go.|N||N||B|begin{figure}[t]|N||B|centering|N||B|includegraphics[width=0.8|B|linewidth]{fig_signal.png}|N||B|caption{The sample-level signal and its trainability. Left: mean question-relevance|N|separates the two Smart-Val populations only partially (AUC 0.639). Right: a 0.4M-parameter|N|head on the same frozen features reaches 0.837.}|N||B|label{fig:signal}|N||B|end{figure}"""))

anchor5 = L(r"\subsection{Interpretation: irreversibility, not coarseness}")
s = s.replace(anchor5, L(r"""\subsection{Case studies: where the signals disagree}|N||B|begin{figure}[t]|N||B|centering|N||B|includegraphics[width=0.85|B|linewidth]{fig_heatmap.png}|N||B|caption{Per-token spatial maps for an OCRBench document (post-merge grid).|N|Attention importance is structured; frozen-embedding question relevance is near-random on|N|the same tokens (corr $=0.20$)---the token-level null result of Sec.~|B|ref{sec:methoda},|N|seen directly.}|N||B|label{fig:heat}|N||B|end{figure}|N||N||B|begin{figure}[t]|N||B|centering|N||B|includegraphics[width=0.72|B|linewidth]{gallery_0.png}|N||B|caption{A recovery case (OCRBench Doc-VQA): vanilla and the learned selector read the|N|meeting location; attention-70|B|% answers with the breakfast time instead. Two further|N|cases (idx 549, 591) and a natural-image version of the map comparison are included in the|N|code repository.}|N||B|label{fig:gallery}|N||B|end{figure}|N||N|\subsection{Interpretation: irreversibility, not coarseness}"""))

open(p, "w", encoding="utf-8").write(s)
import re
print("includegraphics count:", len(re.findall(r"includegraphics", s)))
