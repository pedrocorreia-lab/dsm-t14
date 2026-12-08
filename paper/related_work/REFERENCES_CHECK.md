# Related Work: how each reference was checked

Date: 2026-12-08. Prepared with Claude Code for Beatriz + Verónica (WS-B literature task).

**Method.**
- **Metadata.** Each DOI was resolved on Crossref (`api.crossref.org/works/<doi>`). Authors, title, venue, volume, issue and pages were copied from that record.
- **Web search.** Extra checks by web search are listed per row.
- **Abstracts.** Only two abstracts could be read: ENFS-Uni0 and ADP, via Semantic Scholar. The UnimNeuron description comes from the README of the upstream repository.
- **Statements about content.** Every other statement about what a paper does uses well-known facts or the abstract fragments shown by search engines.

**Before submission, someone in the group must tick the right-hand column after opening the paper.** NOVA gives access to IEEE, Elsevier, Springer and ACM.

## A. Bibliographic details still to confirm

| Key | What is unconfirmed |
|-----|---------------------|
| `lughofer2011book` | Volume number in the series Studies in Fuzziness and Soft Computing (Crossref does not give it). Left out of the entry. |
| `bifet2009hat` | LNCS volume number (believed 5772). Left out of the entry. |
| `dawid1984prequential` | End page 292 (Crossref gives only the first page, 278). |
| `angelov2008architectures` | Issue number (Crossref does not give it). Left out of the entry. |
| `gomes2017arf` | The Crossref record misspells "Pfharinger". The .bib uses the correct spelling, Pfahringer. |
| `lu2019review` | Crossref still holds the 2018 early-access record. Vol 31(12):2346–2363 (2019) was confirmed by web search. |
| `unimneuron2026code` | `@misc` for the upstream repository at the commit recorded in `src/baseline/UPSTREAM.md`. Check that the group wants to cite the code as well as the paper. |

## B. References and the claims made about them

| Key | DOI | Used in | Claim made in the text | Checked against | To check in full text |
|-----|-----|---------|------------------------|-----------------|-----------------------|
| `angelov2004ets` | 10.1109/TSMCB.2003.817053 | 2.1 | eTS: online identification of Takagi–Sugeno models from recursively updated statistics | Title and general knowledge | ☐ |
| `kasabov2002denfis` | 10.1109/91.995117 | 2.1 | DENFIS: evolving neural-fuzzy system based on online clustering | Title and general knowledge | ☐ |
| `lughofer2008flexfis` | 10.1109/TFUZZ.2008.925908 | 2.1 | FLEXFIS: incremental clustering for the antecedents, recursive least squares for the consequents | General knowledge | ☐ |
| `angelov2008eclass` | 10.1109/TFUZZ.2008.925904 | 2.1 | Evolving fuzzy rule-based classifiers from streams (eClass) | Title | ☐ |
| `angelov2008architectures` | 10.1016/j.fss.2008.06.019 | 2.1 | Evolving fuzzy classifier architectures | Title | ☐ |
| `lughofer2011book` | 10.1007/978-3-642-18087-3 | 2.1 | Monograph on EFS | Crossref | – |
| `skrjanc2019survey` | 10.1016/j.ins.2019.03.060 | 2.1 | Survey of evolving fuzzy and neuro-fuzzy systems | Title | – |
| `souza2021enfsuni0` | 10.1016/j.neucom.2021.04.065 | 2.1 | Uni-nullneurons from n-uninorms (AND, OR, mixed connections); neuron evolution with extended ADPA | **Abstract** | – |
| `gu2018adp` | 10.1016/j.ins.2018.05.030 | 2.1 | Autonomous data partitioning (ADP/ADPA) | **Abstract** | – |
| `souza2026unimneuron` | 10.1109/fuzz69877.2026.11626369 | 2.1 | Automatic connective selection; prequential evaluation | Upstream README + Crossref | ☐ Is the prequential claim in the paper itself? |
| `unimneuron2026code` | (URL + commit) | 2.1 | Global statistics, rule creation, merge, deletion by lowest support under the cap | **Our own reading of the code** (CLAUDE.md §2) | – |
| `rong2006safis` | 10.1016/j.fss.2005.12.011 | 2.2 | Adds and removes rules according to their "influence" | Abstract fragments via web search | ☐ |
| `angelov2011etsplus` | 10.1109/TSMCB.2010.2098866 | 2.2 | Online structure simplification based on utility, plus input selection | Abstract fragment via web search | ☐ The text does **not** claim age-based removal |
| `pratama2014panfis` | 10.1109/TNNLS.2013.2271933 | 2.2 | Starts with an empty rule base; grows, prunes and merges rules and fuzzy sets based on statistical contribution | Abstract fragments via web search | ☐ |
| `lughofer2011redundancies` | 10.1007/s12530-011-9032-3 | 2.2 | Online detection and merging of redundant rules and fuzzy sets | Title and general knowledge | ☐ |
| `lughofer2011drifts` | 10.1016/j.asoc.2010.07.003 | 2.2 | Detection plus reaction; rule age for detection; gradual forgetting in antecedents and consequents; forgetting factor set from drift intensity | Abstract fragments and keywords via web search | ☐ **Most important to confirm** |
| `bifet2009hat` | 10.1007/978-3-642-03915-7_22 | 2.2 | HAT: ADWIN at the nodes; a subtree is replaced by its alternate | General knowledge | ☐ |
| `gomes2017arf` | 10.1007/s10994-017-5642-8 | 2.2 | ARF: background tree on warning, replacement on drift | General knowledge | ☐ |
| `gama2014survey` | 10.1145/2523813 | 2.3 | Survey of drift types and adaptation | Title | – |
| `lu2019review` | 10.1109/TKDE.2018.2876857 | 2.3 | Review of concept drift | Title | – |
| `gama2004ddm` | 10.1007/978-3-540-28645-5_29 | 2.3 | DDM: warning and drift levels when the error rises above its minimum | General knowledge | ☐ |
| `bifet2007adwin` | 10.1137/1.9781611972771.42 | 2.3 | Adaptive window; sub-window means compared with a Hoeffding-type bound; guarantees on false positive and false negative rates | General knowledge (the guarantees are stated in the abstract) | ☐ |
| `dawid1984prequential` | 10.2307/2981683 | 2.4 | Origin of prequential (test-then-train) evaluation | General knowledge | – |
| `gama2013evaluating` | 10.1007/s10994-012-5320-9 | 2.4 | Prequential error with sliding windows and fading factors | General knowledge | ☐ |
| `bifet2015efficient` | 10.1145/2783258.2783372 | 2.4 | Accuracy can be high for a majority-class classifier; Cohen's κ of a constant classifier is 0 (definition, not a claim about the paper); the paper proposes κm, a kappa against the majority-class classifier | Waikato repository record via web search | ☐ Confirm the κm definition |
| `zliobaite2015temporal` | 10.1007/s10994-014-5441-4 | 2.4 | Accuracy and kappa fail under temporal dependence; a combined measure is recommended | Abstract fragments via web search | ☐ |
| `agrawal1993database` | 10.1109/69.250074 | Experimental Setup | Agrawal generator | Crossref | – |
| `street2001sea` | 10.1145/502512.502568 | Experimental Setup | SEA generator | Crossref | – |

## C. Statements that depend on our own results or design

- **§2.1, "As we show in Section~\ref{sec:results} …":** the label must match the Results section.
- **§2.4, last sentence:** adapted on 2026-12-08 to the frozen metrics (κ main, windowed κ drop/recovery; DECISIONS.md).
- **§2.5 Positioning:** the "we are not aware of" sentence is a claim of novelty. Keep it cautious. Check that no newer EFS paper (2022–2026) compares responses that are triggered by a detector.

## D. Found but not cited

- **de Campos Souza & Lughofer 2023,** Evolving Systems 14(2):319–341, 10.1007/s12530-022-09455-z. Related to ENFS-Uni0 but tangential to our question.
- **Lughofer et al. 2015,** Gen-Smart-EFS, 10.1007/s12530-015-9132-6. Not needed.
