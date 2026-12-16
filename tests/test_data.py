import pandas as pd

from legalclf import data


def _toy(n_groups: int = 60) -> pd.DataFrame:
    rows = []
    labels = ["cited", "applied", "followed"]
    for g in range(n_groups):
        for k in range(3):
            rows.append({"case_id": f"C{g}_{k}", "label": labels[(g + k) % 3],
                         "title": f"Case {g}", "text": f"text {g} {k}"})
    return pd.DataFrame(rows)


def test_rows_sharing_text_are_linked_across_titles():
    df = pd.DataFrame({
        "case_id": ["a", "b", "c", "d"],
        "label": ["cited"] * 4,
        "title": ["A v B", "C v D", "C v D", "E v F"],
        "text": ["same passage", "same passage", "other", "lonely"],
    })
    g = data.link_groups(df)
    assert g[0] == g[1] == g[2]  # a-b share text, b-c share title
    assert g[3] != g[0]


def test_no_group_in_two_splits_and_all_splits_used():
    df = _toy()
    split = data.make_splits(df, seed=1, big_frac=0.5, n_folds=5)
    groups = data.link_groups(df)
    per_group = pd.DataFrame({"g": groups, "s": split}).groupby("g")["s"].nunique()
    assert (per_group == 1).all()
    assert set(split) == {"train", "val", "test"}


def test_big_group_always_in_train():
    df = _toy()
    big = pd.DataFrame([{"case_id": f"B{i}", "label": "cited", "title": "Huge v Case", "text": f"b{i}"} for i in range(40)])
    df = pd.concat([df, big], ignore_index=True)
    split = data.make_splits(df, seed=3, big_frac=0.1, n_folds=5)
    assert (split[df["title"] == "Huge v Case"] == "train").all()


def test_model_input_with_and_without_title():
    df = pd.DataFrame({"title": ["A v B"], "text": ["the passage"]})
    assert data.model_input(df, with_title=False) == ["the passage"]
    assert data.model_input(df, with_title=True) == ["A v B || the passage"]


def test_crop_keeps_short_text_and_centres_on_citation():
    assert data.crop_around_citation("Smith v Jones", "short text", chars=100) == "short text"
    text = "a" * 500 + " as held in Smith v Jones, which we applied " + "b" * 500
    out = data.crop_around_citation("Smith v Jones [2001] HCA 1", text, chars=100)
    assert len(out) == 100 and "smith" in out.lower()
    # citation not found -> the start of the passage
    assert data.crop_around_citation("Nobody v Here", text, chars=50) == text[:50]
    # citation near the end -> window still full length
    end = "c" * 300 + " Smith v Jones"
    assert len(data.crop_around_citation("Smith v Jones", end, chars=100)) == 100


def test_load_drops_empty_text(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({
        "case_id": ["1", "2", "3"],
        "case_outcome": ["cited", "applied", "cited"],
        "case_title": ["A", "B", "C"],
        "case_text": ["  some text ", "", None],
    }).to_csv(p, index=False)
    df = data.load(p)
    assert list(df.columns) == ["case_id", "label", "title", "text"]
    assert df["text"].tolist() == ["some text"]
