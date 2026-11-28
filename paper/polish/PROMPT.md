You are a native-English copy editor for an applied-mathematics modelling competition paper (APMCM 2026, Problem A: flood mapping from optical/SAR images, area uncertainty, intensity grading, regional assessment, shelter optimization). Judges are university professors who skim many papers.

Input: `main_flat.tex` in this folder (the whole main body in one file; each original file is wrapped in `%%%% BEGIN FILE ...` / `%%%% END FILE ...` markers).

Task: write a polished copy to `main_polished.tex` in this folder. Do NOT modify `main_flat.tex`.

Goals:
- Clearer, more fluent, more concise academic English; fix grammar, awkward phrasing, run-on sentences and unclear references ("this", "it").
- Make topic sentences of paragraphs state the point first, so a skimming judge gets the message.
- Keep a neutral, factual tone; no hype words ("novel", "groundbreaking", "remarkable", "comprehensive", "robustly", "leverage", "delve", "crucial").

Hard rules (violating any of these makes the edit unusable):
1. Do not change any number, unit, percentage, interval, sign or count, and do not add new claims, results, citations or facts.
2. Keep every LaTeX command, environment, \label, \ref, \cite, math expression, table cell and figure/table caption structure intact. Do not change table contents. You may reword caption text and prose only.
3. Keep the `%%%% BEGIN FILE` / `%%%% END FILE` markers and the order of all content exactly, so each file can be mapped back.
4. The total length of prose must not grow: aim for equal or slightly shorter (the paper is at its 25-page limit).
5. English only. Keep British spelling as in the original ("modelling", "normalization" is fine as is; do not switch spellings wholesale).
6. Leave the letter section's addressing lines ("To:", "Subject:", "Dear Director", "Sincerely") as they are.
7. Do not touch the preamble, `\input{sections/appendix}` or anything outside the BEGIN/END markers.

When done, also write `CHANGES.md` in this folder: a short list (max 40 bullets) of the most important kinds of edits you made, with 1-2 examples each (before → after).
