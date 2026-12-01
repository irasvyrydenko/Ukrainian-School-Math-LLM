import glob
import json
import os
import re
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

from evaluate import normalize

SEED = 42
TRAIN_COLS = {"id", "skill", "skill_title", "statement", "answer"}
TEST_COLS = {"id", "skill", "skill_title", "statement"}


def find_data_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in [".", "..", os.path.join(here, "..")]:
        if os.path.exists(os.path.join(d, "train.csv")):
            return d
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("train.csv not found")


def load(data_dir=None):
    data_dir = data_dir or find_data_dir()
    read = lambda f: pd.read_csv(os.path.join(data_dir, f), dtype=str, keep_default_na=False)
    return read("train.csv"), read("test.csv"), read("sample_submission.csv")


def _template(s):
    return re.sub(r"\d+([.,]\d+)?", "#", s.lower()).strip()


def check(train, test):
    assert TRAIN_COLS <= set(train.columns), TRAIN_COLS - set(train.columns)
    assert TEST_COLS <= set(test.columns), TEST_COLS - set(test.columns)
    assert train.id.is_unique and test.id.is_unique
    assert not set(train.id) & set(test.id)
    bad = train[train.answer.map(normalize) != train.answer]
    fmt = Counter(re.sub(r"\d+", "9", a) for a in train.answer)
    tr_t, te_t = set(train.statement.map(_template)), set(test.statement.map(_template))
    return {
        "n_train": len(train),
        "n_test": len(test),
        "answer_formats": dict(fmt.most_common()),
        "non_canonical_answers": bad[["id", "answer"]].to_dict("records"),
        "exact_dup_train_test": len(set(train.statement) & set(test.statement)),
        "template_dup_train_test": len(tr_t & te_t),
        "template_dup_within_train": int(train.statement.map(_template).duplicated().sum()),
        "test_skills_missing_in_train": sorted(set(test.skill) - set(train.skill)),
    }


def split(train, path="splits.json", pool=0.2, dev=0.2, seed=SEED):
    """Split stratified by skill; IDs are saved to json so the split never changes."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    rest, pool_df = train_test_split(train, test_size=pool, stratify=train.skill, random_state=seed)
    val_df, dev_df = train_test_split(rest, test_size=dev / (1 - pool), stratify=rest.skill, random_state=seed)
    s = {"val": sorted(val_df.id), "dev": sorted(dev_df.id), "pool": sorted(pool_df.id)}
    with open(path, "w") as f:
        json.dump(s, f)
    return s
