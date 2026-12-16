"""Load the dataset and split it without leakage.

Each row is one citation: a passage from an Australian court judgment (case_text), the case it cites (case_title) and how
the judgment treats that case (label: cited, applied, followed, distinguished ...).

Leakage: one passage often cites several cases, so the same text appears in several rows under different titles, and the
same cited case appears in many rows. Rows that share a title OR a text are linked into one group, and a group never
crosses splits.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config


def load(path=config.DATA_CSV) -> pd.DataFrame:
    """Read the CSV, drop empty passages, return columns case_id, label, title, text."""
    df = pd.read_csv(path)
    df = df.rename(columns={"case_outcome": "label", "case_title": "title", "case_text": "text"})
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df = df[df["text"] != ""]
    return df[["case_id", "label", "title", "text"]].reset_index(drop=True)


def link_groups(df: pd.DataFrame) -> pd.Series:
    """Group id per row: rows sharing a title or an exact text end up in the same group (union-find)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for title, text in zip(df["title"], df["text"]):
        a, b = find("T:" + title), find("X:" + text)
        if a != b:
            parent[a] = b
    roots = [find("T:" + t) for t in df["title"]]
    ids = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return pd.Series([ids[r] for r in roots], index=df.index, name="group")


def make_splits(df: pd.DataFrame, seed: int = config.SEED, big_frac: float = config.BIG_GROUP_FRAC,
                n_folds: int = config.N_FOLDS) -> pd.Series:
    """Return 'train' / 'val' / 'test' per row. Grouped (no group in two splits) and stratified by label."""
    groups = link_groups(df)
    sizes = groups.map(groups.value_counts())
    split = pd.Series("train", index=df.index, name="split")

    rest = df.index[sizes <= big_frac * len(df)]  # very big groups stay in train
    test_pos = _one_fold(df.loc[rest, "label"], groups.loc[rest], n_folds, seed)
    split.loc[rest[test_pos]] = "test"

    rest2 = df.index[(sizes <= big_frac * len(df)) & (split == "train")]
    val_pos = _one_fold(df.loc[rest2, "label"], groups.loc[rest2], n_folds - 1, seed)
    split.loc[rest2[val_pos]] = "val"
    return split


def _one_fold(y: pd.Series, groups: pd.Series, n_folds: int, seed: int):
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    _, fold = next(sgkf.split(y.to_numpy(), y.to_numpy(), groups.to_numpy()))
    return fold


def save_splits(df: pd.DataFrame, split: pd.Series, path=config.SPLITS_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"case_id": df["case_id"], "split": split}).to_csv(path, index=False)


def load_with_splits(path=config.DATA_CSV, splits_path=config.SPLITS_CSV) -> pd.DataFrame:
    """Dataset + its saved split column (the split is made once and committed, so every model sees the same rows)."""
    df = load(path)
    s = pd.read_csv(splits_path)
    df = df.merge(s, on="case_id", how="inner", validate="one_to_one")
    return df


def crop_around_citation(title: str, text: str, chars: int = 2000) -> str:
    """Keep about `chars` characters of the passage centred on the first mention of the cited case.

    Transformers read at most 512 tokens (~2,000 characters); 34% of passages are longer. The words that show how a case is
    treated ("applied", "followed", "distinguished") sit next to its citation, so a window around the citation keeps them,
    where cutting at the start may not. The first party's name (text before " v ") is searched; it is found in 98.9% of rows.
    """
    if len(text) <= chars:
        return text
    party = title.split(" v ")[0].strip().lower()[:25]
    pos = text.lower().find(party) if party else -1
    if pos < 0:
        return text[:chars]
    start = max(0, min(pos - chars // 2, len(text) - chars))
    return text[start: start + chars]


def model_input(df: pd.DataFrame, with_title: bool) -> list[str]:
    """Text the model reads. with_title adds the cited case's name, so the model knows WHICH citation the label is about."""
    if with_title:
        return (df["title"] + " || " + df["text"]).tolist()
    return df["text"].tolist()


def main() -> None:
    df = load()
    split = make_splits(df)
    save_splits(df, split)
    groups = link_groups(df)
    print(f"rows {len(df)}, groups {groups.nunique()}, largest group {groups.value_counts().iloc[0]}")
    table = pd.crosstab(df["label"], split, margins=True)
    print(table.to_string())
    print((split.value_counts(normalize=True) * 100).round(1).to_string())


if __name__ == "__main__":
    main()
