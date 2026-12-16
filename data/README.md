# Data

`legal_text_classification.csv` (68 MB, 24,985 rows) is **not committed**. Get it from Kaggle
("Legal Citation Text Classification", uploaded by shivamb) and place it here, or set `LEGALCLF_CSV` to its path.

It is built from the **Legal Case Reports** corpus (Filippo Galgani, Federal Court of Australia cases, 2006-2009),
UCI Machine Learning Repository, dataset 239: https://archive.ics.uci.edu/dataset/239/legal+case+reports
(licensed CC BY 4.0 on the UCI page).

Columns: `case_id`, `case_outcome`, `case_title`, `case_text`.
Despite its name, `case_outcome` is **not** who won a case. It is how a judgment treats a case it cites
(cited, referred to, applied, followed, considered, discussed, distinguished, related, affirmed, approved).
`case_title` is the cited case; `case_text` is the passage around the citation.

`splits.csv` (committed) holds the fixed train / val / test assignment per `case_id`, made by `python -m legalclf.data`.
