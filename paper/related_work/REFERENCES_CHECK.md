# Related Work: how each reference was checked

First version 2026-12-08, second pass 2026-12-09 (branch `lit-final`). Prepared with Claude Code
for Beatriz + Verónica (WS-B literature task).

**Method.**
- **Metadata.** Each DOI was resolved on Crossref (`api.crossref.org/works/<doi>`). Authors, title, venue, volume, issue and pages were copied from that record.
- **Missing details.** Details Crossref does not give were confirmed by web search (Springer, publisher and library records). The source is listed per row.
- **Full texts.** Read where an open copy existed (author pages, university repositories, arXiv).
- **Abstracts.** Where there was no open copy, the claim was checked against the official abstract on the repository record.

**Status column.**
- **✔ full text:** checked in the paper itself.
- **✔ abstract:** checked in the official abstract.
- **☐:** bibliographic data checked (Crossref), but the claim was not checked in the full text or the abstract.

## A. Bibliographic details

All resolved on 2026-12-09:

| Key | Detail | How it was confirmed |
|-----|--------|----------------------|
| `lughofer2011book` | Studies in Fuzziness and Soft Computing, **vol. 266** | Springer book record and dblp, via web search |
| `bifet2009hat` | LNCS **vol. 5772** | Springer volume page and BibBase, via web search. Crossref confirms the LNCS series and the editors. |
| `dawid1984prequential` | pp. **278–292** | JSTOR stable URL record and Dawid's own publication list, via web search |
| `angelov2008architectures` | Issue number | Not given by Crossref. Left out of the entry, which is valid BibTeX. |
| `gomes2017arf` | Author spelling | Crossref (and the authors' own preprint) say "Pfharinger"; the .bib uses the correct spelling, Pfahringer |
| `lu2019review` | Vol 31(12):2346–2363 (2019) | Web search. Crossref holds only the 2018 early-access record. |
| `unimneuron2026code` | `@misc` for the upstream repository at the commit in `src/baseline/UPSTREAM.md` | Still to decide: does the group want to cite the code as well as the paper? |

## B. References and the claims made about them

| Key | DOI | Used in | Claim made in the text | Checked against | Status |
|-----|-----|---------|------------------------|-----------------|--------|
| `angelov2004ets` | 10.1109/TSMCB.2003.817053 | 2.1 | eTS: online identification of Takagi–Sugeno models from recursively updated statistics | Title and general knowledge | ☐ |
| `kasabov2002denfis` | 10.1109/91.995117 | 2.1 | DENFIS: evolving neural-fuzzy system based on online clustering | Title and general knowledge | ☐ |
| `lughofer2008flexfis` | 10.1109/TFUZZ.2008.925908 | 2.1 | FLEXFIS: incremental clustering for the antecedents, recursive least squares for the consequents | General knowledge. IEEE page not readable. | ☐ |
| `angelov2008eclass` | 10.1109/TFUZZ.2008.925904 | 2.1 | Evolving fuzzy rule-based classifiers from streams (eClass) | Title | ☐ (low risk) |
| `angelov2008architectures` | 10.1016/j.fss.2008.06.019 | 2.1 | Evolving fuzzy classifier architectures | Title | ☐ (low risk) |
| `lughofer2011book` | 10.1007/978-3-642-18087-3 | 2.1 | Monograph on EFS | Crossref, Springer | – |
| `skrjanc2019survey` | 10.1016/j.ins.2019.03.060 | 2.1 | Survey of evolving fuzzy and neuro-fuzzy systems | Title | – |
| `souza2021enfsuni0` | 10.1016/j.neucom.2021.04.065 | 2.1 | Uni-nullneurons from n-uninorms (AND, OR, mixed connections); neuron evolution with extended ADPA | Abstract (Semantic Scholar) | ✔ abstract |
| `gu2018adp` | 10.1016/j.ins.2018.05.030 | 2.1 | Autonomous data partitioning (ADP/ADPA) | Abstract (Semantic Scholar) | ✔ abstract |
| `souza2026unimneuron` | 10.1109/fuzz69877.2026.11626369 | 2.1 | Automatic connective selection; prequential evaluation | Upstream README and Crossref | ☐ Is the prequential claim in the paper itself? |
| `unimneuron2026code` | (URL + commit) | 2.1 | Global statistics, rule creation, merge, deletion by lowest support under the cap | Our own reading of the code (`paper/supplementary/`) | ✔ |
| `rong2006safis` | 10.1016/j.fss.2005.12.011 | 2.2 | Adds and removes rules according to their "influence" | Abstract fragments via web search. ScienceDirect blocked. | ☐ |
| `angelov2011etsplus` | 10.1109/TSMCB.2010.2098866 | 2.2 | Online structure simplification based on utility, plus input/feature selection | Abstract on the Lancaster eprints record. Quote: "online system structure simplification based on utility and inputs/feature selection". | ✔ abstract |
| `pratama2014panfis` | 10.1109/TNNLS.2013.2271933 | 2.2 | Starts with an empty rule base; adds and removes rules by statistical contribution; merges similar fuzzy sets | Abstract on the Lancaster eprints record. **Text corrected:** the abstract merges fuzzy *sets*, not rules. | ✔ abstract |
| `lughofer2011redundancies` | 10.1007/s12530-011-9032-3 | 2.2 | Online detection and merging of redundant rules and fuzzy sets | Title and general knowledge. Springer needs a login. | ☐ |
| `lughofer2011drifts` | 10.1016/j.asoc.2010.07.003 | 2.2 | Detection plus reaction; the concept of rule age for detection; gradual forgetting of antecedents and consequents; forgetting factor extracted from the drift intensity | Abstract on the Lancaster eprints record. All four points are in the abstract. **Text corrected:** "age of rules (or clusters)" became "the concept of rule age", which is the abstract's wording. The full text is not open. | ✔ abstract |
| `leroy2019parafis` | 10.1109/FUZZ-IEEE.2019.8859000 | 2.2, 2.5 | Explicit detector of abrupt drift (cluster separability); on firing, the most activated rule is replaced by sub-rules from an anticipation module; smooth drift is handled by forgetting with no structural change | **Full text** (arXiv 1907.09285, §III-A, §III-C, §III-D). DOI and pages from Crossref. | ✔ full text |
| `bifet2009hat` | 10.1007/978-3-642-03915-7_22 | 2.2 | HAT: ADWIN at the nodes; a subtree is replaced by its alternate | General knowledge. No readable open copy was found. | ☐ |
| `gomes2017arf` | 10.1007/s10994-017-5642-8 | 2.2, 2.3 | ARF: a background tree starts on warning and replaces the tree on drift; the experiments use ADWIN | **Full text** (authors' preprint, Waikato repository: contributions list, Algorithm 2, §4) | ✔ full text |
| `gama2014survey` | 10.1145/2523813 | 2.3 | Survey of drift types and adaptation | Title | – |
| `lu2019review` | 10.1109/TKDE.2018.2876857 | 2.3 | Review of concept drift | Title | – |
| `gama2004ddm` | 10.1007/978-3-540-28645-5_29 | 2.3 | DDM: warning and drift levels when the error rises above its minimum | Secondary source only: Bifet et al., "Improving Adaptive Bagging Methods", describes p+s ≥ p_min+2s_min (warning) and p_min+3s_min (drift) | ☐ (original not opened) |
| `bifet2007adwin` | 10.1137/1.9781611972771.42 | 2.3 | Window that grows and shrinks automatically; the older part is dropped when two sub-windows have distinct enough averages; Hoeffding bound; bounds on false positive and false negative rates | **Full text** (author's copy, upc.edu: abstract, §3, Theorem 3.1 proof) | ✔ full text |
| `dawid1984prequential` | 10.2307/2981683 | 2.4 | Origin of prequential (test-then-train) evaluation | General knowledge | – |
| `gama2013evaluating` | 10.1007/s10994-012-5320-9 | 2.4 | Prequential error with sliding windows and fading factors | General knowledge. Springer needs a login. | ☐ |
| `bifet2015efficient` | 10.1145/2783258.2783372 | 2.4 | A sliding-window majority classifier can have a positive κ; κm = (p0 − pm)/(1 − pm). (κ = 0 for a constant classifier follows from the definition of κ.) | **Full text** (Waikato repository PDF: §2 issues list, §3 κm definition with the Table 5 example) | ✔ full text |
| `zliobaite2015temporal` | 10.1007/s10994-014-5441-4 | 2.4 | Accuracy and κ fail under temporal dependence; Kappa-Temporal (vs. the Persistent classifier, which predicts the previous label); a combined measure, recommended as the main measure | **Full text** (Waikato repository PDF: abstract, Definition 3, §4.4, §4.5) | ✔ full text |
| `agrawal1993database` | 10.1109/69.250074 | Experimental Setup | Agrawal generator | Crossref | – |
| `street2001sea` | 10.1145/502512.502568 | Experimental Setup | SEA generator | Crossref | – |

**Still ☐ (8 left):**
- **Content claims:** eTS, DENFIS, FLEXFIS, SAFIS, Lughofer 2011 redundancies, HAT, DDM (original), Gama 2013.
- **Prequential claim:** whether the UnimNeuron paper itself evaluates prequentially.
- **Low risk:** eClass and Angelov 2008 architectures are cited for their title only.

**Status at submission (10 Dec 2026):** these items stayed ☐. Their bibliographic data were checked on Crossref, and the claims made about them are standard descriptions of well-known methods, but they were not checked in the full texts.

## C. Statements that depend on our own results or design

- **§2.1, "As we show in Section~\ref{sec:results} …":** the label must match the Results section.
- **§2.4, last sentence:** adapted on 2026-12-08 to the frozen metrics (κ main, windowed κ drop/recovery; DECISIONS.md).
- **§2.5 Positioning: novelty check done on 2026-12-09.** The search covered 2022–2026 papers on EFS or ENFS with drift detection or structural responses.
  - **What it found:** detector-coupled EFS do exist. ParaFIS (2019) has a built-in abrupt-drift detector that triggers one structural response (rule replacement). Its follow-up, "Drift anticipation with forgetting to improve evolving fuzzy system" (ICPR 2020, 10.1109/ICPR48806.2021.9412468), is from the same authors. Other work prunes obsolete rules by density or utility at every step.
  - **What it did not find:** any work that compares several alternative responses under the same detector, separates response from detector with oracle and random triggers, or reports results by drift type.
  - **Text changes:** §2.2 now cites ParaFIS. The first sentence of §2.5 now acknowledges that a detector can drive one built-in response.
  - **Limit:** this was a web search, not a systematic review. Paywalled 2025–2026 papers may have been missed.

## D. Found but not cited

- **de Campos Souza & Lughofer 2023,** Evolving Systems 14(2):319–341, 10.1007/s12530-022-09455-z. Related to ENFS-Uni0 but tangential to our question.
- **Lughofer et al. 2015,** Gen-Smart-EFS, 10.1007/s12530-015-9132-6. Not needed.
- **Leroy, Anquetil, Girard,** "Drift anticipation with forgetting to improve evolving fuzzy system", ICPR 2020, pp. 5836–5843, 10.1109/ICPR48806.2021.9412468 (Crossref). Not cited because its content was not read; ParaFIS covers the point.
