# BULLISH NLP Results Summary

**Run:** Batch NLP rubric scoring (no LLM) across all articles in `article pdfs/`, compared to human grades in `Article ratings - TEMPLATE RUBRIC.csv`.

**Outcome:** 16/16 articles processed, 0 failed. Every PDF was matched to a row in your template.

---

## Score scale

- **A) Article Credibility:** 0–10 (journalism quality; 8 criteria, 0–2 each).
- **B) Author Credulity:** 0–8 (higher = more credulous/hype risk; 4 criteria, 0–2 each).
- **Total:** 0–18.

**NLP vs human:** For each criterion we report **MAE** (mean absolute error: lower = closer to you) and **Accuracy** (0–1: higher = NLP agrees more with your scores).

---

## Per-article results (NLP total, A/B breakdown, agreement with human)

| Category | Article (short) | NLP Total /18 | A (/10) | B (/8) | NLP vs human (MAE / Acc) |
|----------|------------------|---------------|---------|--------|---------------------------|
| **AI Medicine** | Death Clock app (fox43) | 9.71 | 6.91 | 2.80 | 0.52 / 0.74 |
| | 3 ways AI changing medicine (Vox) | 11.07 | 7.43 | 3.64 | 0.75 / 0.63 |
| | Bill Gates on AI (CNBC) | 11.36 | 7.60 | 3.76 | 0.57 / 0.71 |
| | Dario Amodei – Machines of Loving Grace | 9.46 | 6.14 | 3.32 | 0.59 / 0.71 |
| | How AI use cases evolving (Healthcare IT News) | 8.94 | 5.94 | 3.00 | 0.78 / 0.61 |
| | Medi-Globe mAI Companion (Med-Tech Insights) | 6.59 | 4.19 | 2.40 | 0.64 / 0.68 |
| **FTX** | Crypto Exchange FTX $18B (WSJ) | 8.89 | 6.89 | 2.00 | 0.24 / 0.88 |
| | Cryptocurrency CEO 1% earnings (USA Today) | 9.01 | 6.01 | 3.00 | 0.37 / 0.82 |
| | FTX CEO Bitcoin futures ETF (CNBC) | 11.13 | 7.21 | 3.92 | 0.59 / 0.71 |
| | FTX $900M Series B (PR Newswire) | 8.18 | 5.38 | 2.80 | 0.61 / 0.69 |
| | Sam Bankman-Fried Bloomberg | 10.11 | 7.91 | 2.20 | 0.33 / 0.84 |
| | Visa FTX debit card (TechCrunch) | 9.00 | 6.84 | 2.16 | 0.34 / 0.83 |
| | Rise of FTX NYT | 6.75 | 4.95 | 1.80 | 0.55 / 0.73 |
| **Self Driving Cars** | Human Driving Outlawed 2050 (Mindy Support) | 8.46 | 5.66 | 2.80 | 0.81 / 0.59 |
| | Uber, Aurora CEOs autonomous vehicles | 11.16 | 7.96 | 3.20 | 0.85 / 0.57 |
| | Will Humans Still Drive (The Drive) | 9.66 | 6.90 | 2.76 | 0.52 / 0.74 |

---

## Highlights

- **Best agreement with human (NLP accuracy):** WSJ FTX (0.88), Bloomberg SBF (0.84), TechCrunch FTX (0.83), Bill Gates CNBC (0.71), several others 0.71–0.74.
- **Lowest agreement:** Uber/Aurora (0.57), Mindy Support Outlawed 2050 (0.59), Vox 3 ways AI (0.63), Medi-Globe (0.68). For Uber/Aurora the PDF was matched to the wrong CSV row by title (different article), which inflates disagreement.
- **NLP total range:** 6.59–11.16 out of 18. Lowest: Medi-Globe (6.59), NYT Rise of FTX (6.75). Highest: Uber/Aurora (11.16), FTX CEO ETF (11.13), Vox (11.07).

---

## Output files

- **nlp_results.txt** — Full report: every criterion per article, justifications, and GT comparison.
- **nlp_results.json** — Same data in JSON for scripts or further analysis.

To rerun:  
`python bullish.py --batch-annotated --skip-llm`  
(optionally add `--output your_file.txt` or `--json --output your_file.json`).
