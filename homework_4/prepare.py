"""Сборка SSD-пар из зафиксированной версии MaDI-Bench Products."""
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import urlopen
import csv
import hashlib
import json
import os
import re
import unicodedata

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent
REV = "062058d09c8abd97026e6d4e9908b433753f58d3"
BASE = f"https://raw.githubusercontent.com/wbsg-uni-mannheim/MaDI-Bench/{REV}/use%20cases/products/base/input/"
FIELDS = "category brand title description url model mpn capacity interface form".split()
SCHEMAS = [
    "category manufacturer product_name product_description product_url model_name manufacturer_part_number capacity_gb interface form_factor",
    "productCategory brandName name descriptionText productUrl modelName mpn capacityGb interfaceType formFactor",
    "Type Brand ProductTitle Details Link Model PartNo CapacityGB Interface FormFactor",
    "cat mfr name desc link mdl pn cap_gb iface ff",
]


def get_files():
    cache = Path(os.environ.get("MADI_INPUT", Path.home() / ".cache" / "mfdp-madi" / REV))
    files = json.loads((ROOT / "source_files.json").read_text())
    for name, digest in files.items():
        path = cache / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(BASE + quote(name), timeout=90) as response:
                data = response.read()
        header = f"blob {len(data)}".encode() + bytes(1)
        if hashlib.sha1(header + data).hexdigest() != digest:
            raise ValueError(f"Не совпала контрольная сумма: {name}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return cache


def norm(value):
    if pd.isna(value):
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def compact(value):
    return re.sub(r"[^\w]+|_", "", norm(value))


def part_key(row):
    brand, mpn = compact(row.brand), compact(row.mpn)
    if brand and len(mpn) >= 5 and any(c.isdigit() for c in mpn):
        return brand + ":" + mpn
    return ""


def title_capacity(title):
    # Исключаем скорость передачи и ресурс записи. Несколько разных значений неоднозначны.
    cleaned = re.sub(r"\busb\s+\d[.,]\d{3,}\s*[gt]b\b", " ", norm(title))
    hits = re.findall(r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(tb|gb)(?![a-z/]|\s*/)", cleaned)
    sizes = {round(float(value.replace(",", ".")) * (1000 if unit == "tb" else 1), 3)
             for value, unit in hits}
    return sizes.pop() if len(sizes) == 1 else None


def load_data():
    cache = get_files()
    cards = []
    total = 0
    for source, schema in enumerate(SCHEMAS, 1):
        raw = json.loads((cache / f"data/dataset_{source}.json").read_bytes())
        total += len(raw)
        for item in raw:
            row = {field: item[key] for field, key in zip(FIELDS, schema.split(), strict=True)}
            if norm(row["category"]) == "ssd":
                cards.append(dict(row, key=f"{source}:{item['id']}", source=source))
    offers = pd.DataFrame(cards).set_index("key", verify_integrity=True)
    offers["host"] = offers.url.map(lambda x: (urlsplit(x).hostname or "").removeprefix("www.") if x else "")
    offers["title_key"] = offers.title.map(norm)
    offers["part_key"] = offers.apply(part_key, axis=1)
    offers["title_gb"] = offers.title.map(title_capacity)
    offers["capacity"] = pd.to_numeric(offers.capacity, errors="raise")
    pairs = []
    for source in (2, 3, 4):
        for split in ("train", "val", "test"):
            with (cache / f"entitymatching/prod1_to_prod{source}_{split}.csv").open() as stream:
                for row in csv.DictReader(stream):
                    left, right = f"1:{row['id1']}", f"{source}:{row['id2']}"
                    if left in offers.index and right in offers.index:
                        pairs.append((left, right, int(row["label"]), split))
    pairs = pd.DataFrame(pairs, columns=["left", "right", "label", "original_split"])
    pairs.index = pd.Index(pairs.left + "|" + pairs.right, name="pair_id")
    assert pairs.index.is_unique and set(pairs.label) == {0, 1}
    return offers, pairs, total


def identity_groups(offers, pairs):
    graph = nx.Graph()
    graph.add_nodes_from(offers.index)
    graph.add_edges_from(pairs.loc[pairs.label.eq(1), ["left", "right"]].itertuples(index=False, name=None))
    for field in ("part_key", "title_key"):
        for _, block in offers.loc[offers[field].ne("")].groupby(field):
            head, *tail = block.index
            graph.add_edges_from((head, other) for other in tail)
    return {key: min(group) for group in nx.connected_components(graph) for key in group}


def bucket(group):
    value = int(hashlib.sha256(("mfdp-ssd-v1/" + group).encode()).hexdigest()[:12], 16) % 100
    return "train" if value < 60 else "val" if value < 80 else "test"


def make_split(offers, pairs):
    groups = identity_groups(offers, pairs)
    frame = pairs.copy()
    frame["left_group"] = frame.left.map(groups)
    frame["right_group"] = frame.right.map(groups)
    # Обе карточки опубликованного в ДЗ3 примера резервируем за обучением.
    known = {groups[key] for key in offers.index if key.split(":")[1] in {"10565065", "72827975"}}
    assignment = {g: "train" if g in known else bucket(g) for g in set(groups.values())}
    left_fold, right_fold = frame.left_group.map(assignment), frame.right_group.map(assignment)
    frame["split"] = left_fold.where(left_fold.eq(right_fold), "cross_split")
    frame.loc[frame.label.eq(0) & frame.left_group.eq(frame.right_group), "split"] = "conflict"
    return frame


def title_similarity(a, b):
    def tokens(s):
        return set(re.findall(r"[^\W_]+", norm(s)))
    x, y = tokens(a), tokens(b)
    return len(x & y) / len(x | y) if x or y else 0.


def audit_sample(offers, pairs):
    train = pairs.loc[pairs.split.eq("train")]
    pos = train.loc[train.label.eq(1)].sort_index().sample(n=50, random_state=41)
    neg = train.loc[train.label.eq(0)].copy()
    neg["same_brand"] = [compact(offers.at[a, "brand"]) == compact(offers.at[b, "brand"]) and bool(compact(offers.at[a, "brand"]))
                         for a, b in zip(neg.left, neg.right)]
    neg["similarity"] = [title_similarity(offers.at[a, "title"], offers.at[b, "title"]) for a, b in zip(neg.left, neg.right)]
    neg = neg.sort_index().sort_values(["same_brand", "similarity"], ascending=False, kind="stable").head(50)
    sample = pd.concat([pos, neg])[pairs.columns].sort_index().sample(frac=1, random_state=72)
    return sample


def stratified_split(offers, pairs):
    """Распределяем группы целиком, сохраняя классы и проверенные обучающие примеры."""
    initial = make_split(offers, pairs)
    audited = audit_sample(offers, initial)
    fixed = set(audited.left_group) | set(audited.right_group)
    group_of = identity_groups(offers, pairs)
    fixed.update(group_of[k] for k in group_of if k.split(":")[1] in {"10565065", "72827975"})
    folds = ("train", "val", "test")
    shares = (0.6, 0.2, 0.2)
    groups = sorted(set(group_of.values()))
    part = {g: 0 if g in fixed else folds.index(bucket(g)) for g in groups}
    valid = initial.loc[initial.split.ne("conflict")]
    positives = valid.loc[valid.label.eq(1)].left_group.value_counts()
    neighbors = {g: {} for g in groups}
    for a, b in valid.loc[valid.label.eq(0), ["left_group", "right_group"]].itertuples(index=False, name=None):
        neighbors[a][b] = neighbors[a].get(b, 0) + 1
        neighbors[b][a] = neighbors[b].get(a, 0) + 1

    # Три строки: группы, положительные и отрицательные пары внутри части.
    totals = (len(groups), int(valid.label.sum()), int(valid.label.eq(0).sum()))
    counts = [[0] * 3 for _ in totals]
    for g, fold in part.items():
        counts[0][fold] += 1
        counts[1][fold] += int(positives.get(g, 0))
        counts[2][fold] += sum(w for h, w in neighbors[g].items() if g < h and part[h] == fold)

    def loss(matrix):
        return sum((count / total - share) ** 2
                   for row, total in zip(matrix, totals)
                   for count, share in zip(row, shares))

    while True:
        best_loss, move = loss(counts), None
        for g in groups:
            if g in fixed:
                continue
            source = part[g]
            edges = [0, 0, 0]
            for h, weight in neighbors[g].items():
                edges[part[h]] += weight
            for dest in range(3):
                if dest == source:
                    continue
                trial = [row.copy() for row in counts]
                for row, value in zip(trial[:2], (1, int(positives.get(g, 0)))):
                    row[source] -= value
                    row[dest] += value
                trial[2][source] -= edges[source]
                trial[2][dest] += edges[dest]
                candidate = loss(trial)
                if candidate < best_loss - 1e-12:
                    best_loss, move = candidate, (g, dest, trial)
        if move is None:
            break
        group, dest, counts = move
        part[group] = dest
    result = initial.rename(columns={"split": "initial_split"})
    left = result.left_group.map(part)
    right = result.right_group.map(part)
    result["split"] = left.map(dict(enumerate(folds))).where(left.eq(right), "cross_split")
    result.loc[result.initial_split.eq("conflict"), "split"] = "conflict"
    assert result.loc[audited.index, "split"].eq("train").all()
    return result


def pair_features(offers, pairs):
    values = {}
    a, b = pairs.left.map(offers.title), pairs.right.map(offers.title)
    values["title_jaccard"] = [round(title_similarity(x, y), 6) for x, y in zip(a, b)]
    for field in ("mpn", "brand", "model", "interface", "form"):
        clean = offers[field].map(norm)
        x, y = pairs.left.map(clean), pairs.right.map(clean)
        values[field + "_equal"] = x.eq(y).astype("Int64").where(x.ne("") & y.ne(""))
    x, y = pairs.left.map(offers.capacity), pairs.right.map(offers.capacity)
    values["capacity_gap_gb"] = (x - y).abs()
    for side in ("left", "right"):
        ids = pairs[side]
        title_gb, field_gb = ids.map(offers.title_gb), ids.map(offers.capacity)
        values[side + "_capacity_conflict"] = title_gb.ne(field_gb).astype("Int64").where(title_gb.notna() & field_gb.notna())
    return pd.DataFrame(values, index=pairs.index)


def build(offers, pairs, audit):
    out = stratified_split(offers, pairs)
    source_sample = audit_sample(offers, make_split(offers, pairs))
    assert audit.index.is_unique and set(audit.index) == set(source_sample.index)
    assert audit.label.equals(out.loc[audit.index, "label"])
    agrees = ((audit.label.eq(1) & audit.decision.eq("вероятно совпадают")) |
              (audit.label.eq(0) & audit.decision.eq("разные варианты")))
    out["audit_status"] = "вне разбора"
    out.loc[audit.index, "audit_status"] = agrees.map({True: "согласуется", False: "перепроверить"})
    out["use_for_training"] = out.split.eq("train") & out.audit_status.ne("перепроверить")
    return out.join(pair_features(offers, out))


def split_checks(offers, pairs):
    folds = ("train", "val", "test")
    result = []
    for i, first in enumerate(folds):
        for second in folds[i + 1:]:
            parts = [pairs.loc[pairs.split.eq(f)] for f in (first, second)]
            ids = [set(p.left) | set(p.right) for p in parts]
            groups = [set(p.left_group) | set(p.right_group) for p in parts]
            row = {"части": f"{first} / {second}", "карточки": len(ids[0] & ids[1]),
                   "группы": len(groups[0] & groups[1])}
            for field, name in (("title_key", "точные названия"), ("part_key", "бренд и артикул"), ("host", "домены")):
                a, b = [set(offers.loc[sorted(k), field]) - {""} for k in ids]
                row[name] = len(a & b)
            result.append(row)
    result = pd.DataFrame(result).set_index("части")
    assert result.drop(columns="домены").eq(0).all().all()
    assert pairs.groupby("split").label.nunique().loc[list(folds)].eq(2).all()
    return result


def export(offers, pairs):
    audit = pd.read_csv(ROOT / "data" / "label_audit.csv", index_col="pair_id")
    dataset = build(offers, pairs, audit)
    split_checks(offers, dataset)
    dataset.to_csv(ROOT / "data" / "ssd_pairs.csv", lineterminator="\n")
    return dataset, audit


if __name__ == "__main__":
    offers, pairs, _ = load_data()
    dataset, _ = export(offers, pairs)
    print(pd.crosstab(dataset.split, dataset.label))
