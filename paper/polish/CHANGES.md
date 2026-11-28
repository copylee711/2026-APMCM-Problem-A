# Summary of Editorial Changes (`main_flat.tex` → `main_polished.tex`)

Prose length was reduced by ~6.9% in words (9,976 → 9,285) and ~2.1% in characters while keeping every number, unit, interval, sign, math expression, table cell, label, reference, citation, marker, preamble, reference list and letter addressing line intact.

## Main Types of Edits

- **Front-loaded topic sentences for skimming readers**: Moved the main takeaway to the opening clause of key paragraphs across the introduction, results, ablation, grading, assessment and sensitivity sections.
  - *Before (P2 ablation)*: "Figure~\ref{fig:p2abl} shows a clear pattern. With a single source region, ``reasonable'' additions make transfer \emph{worse}..."
    *After*: "Event diversity drives cross-region gains, whereas single-region additions make transfer \emph{worse} (Figure~\ref{fig:p2abl})."
  - *Before (P1 post-processing)*: "The 0.5 threshold is conservative because positives are only about 19\% of pixels... The aggregate error falls from $-7.6\%$ to $-1.3\%$ at almost unchanged IoU (0.788)."
    *After*: "Cross-fitted threshold tuning cuts aggregate area error from $-7.6\%$ to $-1.3\%$ at nearly unchanged IoU (0.788), correcting the conservative 0.5 threshold when positives comprise only about 19\% of pixels."

- **Fixed grammar, subject–verb agreement and awkward phrasing**: Corrected grammatical slips, unnatural collocations and ambiguous wording.
  - *Before (P1 key factors)*: "SHAP (Shapley additive explanation) values of the LightGBM model ranks SAR neighbourhood means first"
    *After*: "LightGBM SHAP---Shapley additive explanation---values rank SAR neighbourhood means first"
  - *Before (Abstract, P4)*: "ranks Yunbiao first in at least 95\% of 6000 Monte Carlo draws (first or second)"
    *After*: "ranks Yunbiao first (first or second in at least 95\% of 6000 Monte Carlo draws)"

- **Eliminated unclear pronoun references ("this", "it", "that")**: Replaced vague pronouns with explicit antecedents so sentences stand alone cleanly.
  - *Before (Abstract)*: "how large the area is and how uncertain that is."
    *After*: "how large the area is, and how uncertain that estimate is."
  - *Before (Introduction)*: "what can be known from the images available at that time, how wrong it may be"
    *After*: "what can be inferred from imagery available then, how inaccurate those estimates may be"

- **Broke up run-on and heavily nested sentences**: Split overloaded multi-clause sentences into shorter, parallel statements without adding length.
  - *Before (P5 task)*: "Within 24--48\,h after the breach, decide which $K$ collective shelters to open and assign residents of flooded areas to reachable shelters; people whom no opened shelter can take by road are carried by assault boats to the edge of the flooded section and then to an opened shelter within 15\,km, up to a daily boat capacity, and they occupy beds there like everyone else; demand beyond all capacities is left unsheltered."
    *After*: "Within 24--48\,h after the breach, planners must choose $K$ collective shelters to open and assign flooded residents to reachable sites. People who cannot reach an open shelter by road are ferried by assault boats to the flood edge and transferred to an open shelter within 15\,km, up to daily boat capacity, occupying beds alongside road arrivals; demand exceeding all capacities remains unsheltered."
  - *Before (Abstract, P5)*: "...55\% fewer than without remote sensing; with halved capacity the gain is only 3\%, so capacity becomes the priority."
    *After*: "...55\% fewer than without remote sensing. When capacity is halved, this gain falls to 3\%, making capacity the priority."

- **Removed sentence-initial numerals and sentence fragments**: Recast sentences starting with bare figures or telegraphic noun fragments into complete academic prose.
  - *Before (P3 sampling)*: "310 points were drawn in two rounds..."
    *After*: "Across two rounds we drew 310 points..."
  - *Before (P5 supply)*: "301 candidate shelters from POIs: emergency shelters (capacity 2000)..."
    *After*: "From POIs we identify 301 candidate shelters with type-based capacities (A8, not surveyed): emergency shelters (2000)..."

- **Tightened wordy transitions and meta-signposting**: Replaced filler openings ("Figure X shows the idea", "The pipeline is summarized in Fig. X") with integrated parenthetical figure citations that carry substantive meaning.
  - *Before (P2 PPI)*: "Figure~\ref{fig:s2} shows the idea. Even C45 leaves a regional bias of $-28\%$ / $+18\%$... Prediction-powered inference (PPI) \cite{ppi,ppipp} combines the full map with these labels."
    *After*: "Even C45 retains regional biases of $-28\%$ / $+18\%$ (seed 0, used in all correction experiments below), which prediction-powered inference (PPI) \cite{ppi,ppipp} removes by combining the full map with a few dozen target-region tiles labelled by an analyst (Figure~\ref{fig:s2})."
  - *Before (P3 pipeline)*: "The pipeline is summarized in Fig.~\ref{fig:s3}. For each LT-1B scene..."
    *After*: "Same-orbit change detection and decision fusion (Fig.~\ref{fig:s3}) produce an exactly balanced water budget (Table~\ref{tab:transfer})."

- **Clarified technical phrasing without altering meaning**: Replaced imprecise or informal verbs ("hurt", "erasing", "ordered finely", "robust") with exact, neutral academic phrasing.
  - *Before (Data)*: "Its labels were produced by erasing Otsu water masks of NDWI and HH+HV and then corrected manually"
    *After*: "Because its labels were derived by differencing Otsu water masks of NDWI and HH+HV followed by manual correction"
  - *Before (P4 ranking)*: "so the first tier of six towns is robust, while ranks 3--6 should not be ordered finely."
    *After*: "separating the top six towns cleanly while ranks 3--6 cannot be distinguished reliably."

- **Strengthened action-oriented clarity in the recommendation letter**: Converted passive or fragmentary bullet headings and instructions into direct, concise operational guidance while preserving all addressing lines verbatim.
  - *Before (Letter, item 3)*: "\textbf{3. Field checklist.} (a) Shelters at the edge of mapped floods: Yunbiao No.\,2 Middle School was selected by every plan, but was later flooded nearly 5\,m deep; each such shelter needs a backup in the same town. (b) Bridges and low sections on the only road into a village."
    *After*: "\textbf{3. Follow a field checklist.} (a) Verify edge-of-flood shelters and assign same-town backups: Yunbiao No.\,2 Middle School was chosen by every plan yet later flooded nearly 5\,m deep. (b) Inspect bridges and low sections on single-access village roads."
  - *Before (Letter, item 4)*: "\textbf{4. Data for the next update.} A new radar image from the same orbit as an earlier pre-flood image (it allows reliable change detection)..."
    *After*: "\textbf{4. Collect data for the next update.} Gather a new radar image from the same orbit as a pre-flood scene (enabling reliable change detection)..."

- **Polished figure and table captions for conciseness**: Streamlined verbose caption phrasing while keeping every label, symbol and factual detail intact.
  - *Before (Table~\ref{tab:p1})*: "Model ladder. CV = spatial block 5-fold; cross-region columns give F1 / relative area error."
    *After*: "Model comparison across spatial block 5-fold CV and cross-region transfer (F1 / relative area error)."
  - *Before (Figure~\ref{fig:p3bars})*: "(a) Water transfer components; (b) water surface of Liulan Reservoir: 2.8--3.2\km before the event, 2.20\km at 18:41 on 6 July and 0.16\km on 12--13 July."
    *After*: "(a) Water-transfer components; (b) Liulan Reservoir surface area: 2.8--3.2\km pre-event, 2.20\km at 18:41 on 6 July and 0.16\km on 12--13 July."
