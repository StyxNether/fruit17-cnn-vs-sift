"""A-3：分层划分 → data/splits/（角色 A）。

产出（列均为 relpath,label,split；relpath 相对数据根、正斜杠；行按 relpath 字典序升序）：
  split_v1.csv       主划分：每类训练 40、验证 30，其余测试
  split_n40_v1.csv   与主划分逐字节相同
  split_n30_v1.csv   每类训练集 = 主划分训练集按 relpath 升序的前 30 张；多出的每类 10 张标 unused
                      （不属于该档位的任何集合）；验证 / 测试与主划分相同
  split_n50_v1.csv   每类训练集 = 主划分训练集 40 张 + 主划分测试集按 relpath 升序的前 10 张；
                      测试集 = 主划分测试集去掉这 10 张；验证集不变（docs/04 E-002）
  三份扫描清单与主划分行数、行序完全相同，只有 split 列可能不同。

生成规则：
  1. 可用清单 = <数据根>/fruits/<类别>/*.jpg（只收 .jpg，按 relpath 字典序升序），再剔除
     data/audit/duplicates_v1.csv（列 relpath_a,relpath_b,type,score）里的重复图：对全部图对做
     并查集求连通分量，每组保留「文件名最小」的一张（文件名字典序，同名按 relpath 升序）——
     规则同 src/a_data/audit.py。被剔除的只是清单里的行，原始文件不动。
  2. 主划分：用一个 random.Random(SPLIT_SEED) 实例，按 apple→pear 的顺序逐类
     rng.sample(该类可用列表, len(可用列表)) 取全排列；前 40 张 train、接着 30 张 val、其余 test。
  3. 某类可用数 < 训练 + 验证时直接报错；n50 还要求每类测试集 >= 10 张。

种子：SPLIT_SEED = 2026（docs/00 第 7 节，冻结）。可复现性取决于可用清单、种子与 Python 标准库
random.sample 的实现（本机 Python 3.13.13）；换 Python 版本需重新确认两次生成结果一致。

冻结含义：清单落盘即冻结（docs/00 第 1 节）。目标文件已存在时拒绝覆盖并提示，除非显式传 --force。
--force 是有意打破冻结：已经依赖旧清单的指标文件都要重跑；正式改口径应升版本号（_v2）
并在 docs/04 登记，而不是原地覆盖。

运行（项目根目录）：python -m src.a_data.make_splits [--force]
"""

import argparse
import csv
import io
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from PIL import Image

from ..interfaces._common import LABELS, PROJECT_ROOT, Sample, data_root

SPLIT_SEED = 2026            # 划分种子（docs/00 第 7 节，冻结）
TRAIN_PER_CLASS = 40         # 主划分每类训练张数
VAL_PER_CLASS = 30           # 主划分每类验证张数
SCAN_NS = (30, 40, 50)       # 样本量扫描档位，各出一份 split_n{N}_v1.csv
N50_EXTRA_PER_CLASS = 10     # n50：每类从主划分测试集补入训练集的张数

RAW_SUBDIR = "fruits"        # 原始图相对数据根的目录：<数据根>/fruits/<类别>/<文件>
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"                       # 输出目录
DUPLICATES_CSV = PROJECT_ROOT / "data" / "audit" / "duplicates_v1.csv"  # 输入：重复图清单

SPLITS = ("train", "val", "test")
UNUSED = "unused"            # 仅扫描清单使用：不属于该档位的任何集合
ALL_SPLIT_VALUES = SPLITS + (UNUSED,)
CSV_HEADER = ("relpath", "label", "split")
DUPLICATES_HEADER = ("relpath_a", "relpath_b", "type", "score")


class Row(NamedTuple):
    relpath: str   # 相对数据根，正斜杠
    label: int     # 标签索引（docs/00 第 6.1 节）
    split: str     # train / val / test / unused


# ---------------------------------------------------------------- 路径与清单 CSV 读写


def split_filename(n_per_class: int | None = None) -> str:
    """主划分 → split_v1.csv；扫描档位 N → split_n{N}_v1.csv。"""
    return "split_v1.csv" if n_per_class is None else f"split_n{n_per_class}_v1.csv"


def split_path(n_per_class: int | None = None, splits_dir: Path | None = None) -> Path:
    """划分清单的完整路径；splits_dir 省略时用模块常量 SPLITS_DIR。"""
    base = SPLITS_DIR if splits_dir is None else splits_dir
    return base / split_filename(n_per_class)


def render_csv(rows: Iterable[Row]) -> str:
    """把行渲染成清单 CSV 文本（UTF-8、LF、首行表头）。"""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_HEADER)
    for row in rows:
        writer.writerow([row.relpath, row.label, row.split])
    return buf.getvalue()


def write_rows(path: Path, rows: Iterable[Row]) -> None:
    """写清单 CSV；父目录不存在时一并创建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_csv(rows), encoding="utf-8", newline="\n")


def read_rows(path: Path) -> list[Row]:
    """读清单 CSV（列 relpath,label,split），校验取值，按 relpath 升序返回。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到清单：{path.name}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or tuple(reader.fieldnames) != CSV_HEADER:
            raise ValueError(f"{path.name} 的表头应为 {','.join(CSV_HEADER)}，收到 {reader.fieldnames}")
        rows: list[Row] = []
        for lineno, item in enumerate(reader, start=2):
            try:
                label = int(item["label"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name} 第 {lineno} 行的 label 不是整数：{item['label']!r}") from exc
            if not 0 <= label < len(LABELS):
                raise ValueError(f"{path.name} 第 {lineno} 行的 label 超出范围：{label}")
            if item["split"] not in ALL_SPLIT_VALUES:
                raise ValueError(f"{path.name} 第 {lineno} 行的 split 非法：{item['split']!r}")
            relpath = item["relpath"] or ""
            if "\\" in relpath or relpath.startswith("/"):
                raise ValueError(f"{path.name} 第 {lineno} 行的 relpath 必须是相对路径且用正斜杠：{relpath!r}")
            rows.append(Row(relpath, label, item["split"]))
    rels = [row.relpath for row in rows]
    if len(set(rels)) != len(rels):
        dup = sorted({r for r in rels if rels.count(r) > 1})
        raise ValueError(f"{path.name} 有重复的 relpath：{dup[:5]}")
    rows.sort(key=lambda row: row.relpath)
    return rows


# ---------------------------------------------------------------- 纯逻辑：可用清单


def scan_available(root: Path, raw_subdir: str = RAW_SUBDIR) -> list[Sample]:
    """扫描 <root>/<raw_subdir>/<类别>/*.jpg，返回全部原图（未去重），按 relpath 升序。只收 .jpg。

    每个文件完整解码一次：读不出来的图直接报错，不让坏图进入即将冻结的清单。
    """
    samples: list[Sample] = []
    problems: list[str] = []
    for label, name in enumerate(LABELS):
        cls_dir = root / raw_subdir / name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"找不到类别目录：{raw_subdir}/{name}（数据根下）")
        for path in sorted(cls_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() != ".jpg":
                continue
            rel = f"{raw_subdir}/{name}/{path.name}"
            try:
                with Image.open(path) as im:
                    im.load()
            except Exception as exc:  # noqa: BLE001 - 任何解码失败都算坏图，只记录原因
                problems.append(f"{rel}：{type(exc).__name__}: {exc}")
            samples.append(Sample(rel, label))
    if problems:
        raise ValueError(f"有 {len(problems)} 张图无法解码，不能进入划分清单：" + "；".join(problems[:10]))
    samples.sort(key=lambda s: s.relpath)
    return samples


def read_duplicate_pairs(path: Path) -> list[tuple[str, str]]:
    """读 data/audit/duplicates_v1.csv，返回全部图对 (relpath_a, relpath_b)。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到重复图清单：{path.name}（先运行 python -m src.a_data.audit）")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or tuple(reader.fieldnames) != DUPLICATES_HEADER:
            raise ValueError(
                f"{path.name} 的表头应为 {','.join(DUPLICATES_HEADER)}，收到 {reader.fieldnames}"
            )
        return [(item["relpath_a"], item["relpath_b"]) for item in reader]


def choose_exclusions(relpaths: Iterable[str], pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """按重复图对求连通分量，返回 {被剔除的 relpath: 所在组保留的 relpath}。

    每组保留「文件名最小」的一张（文件名字典序，如 10.jpg < 2.jpg；同名按 relpath 升序），
    其余剔除——规则同 src/a_data/audit.py。图对里出现扫描清单之外的路径说明两份输入不一致，直接报错。
    """
    known = set(relpaths)
    unknown = sorted({rel for pair in pairs for rel in pair if rel not in known})
    if unknown:
        raise ValueError(
            f"重复图清单里有 {len(unknown)} 个路径不在扫描到的原图中（前缀或目录是否一致？），例如："
            + ", ".join(unknown[:5])
        )
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # 路径减半
            x = parent[x]
        return x

    for a, b in pairs:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            parent[hi] = lo
    groups: dict[str, list[str]] = defaultdict(list)
    for rel in parent:
        groups[find(rel)].append(rel)
    excluded: dict[str, str] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        keep = min(members, key=lambda rel: (PurePosixPath(rel).name, rel))
        for rel in members:
            if rel != keep:
                excluded[rel] = keep
    return excluded


def usable_by_class(samples: Iterable[Sample], excluded: Mapping[str, str]) -> dict[str, list[str]]:
    """可用清单：扫描结果去掉被剔除的重复图。按类别分组，组内按 relpath 升序。"""
    usable: dict[str, list[str]] = {name: [] for name in LABELS}
    for sample in samples:
        if sample.relpath not in excluded:
            usable[LABELS[sample.label]].append(sample.relpath)
    for rels in usable.values():
        rels.sort()
    return usable


# ---------------------------------------------------------------- 纯逻辑：划分


def split_rows(
    usable: Mapping[str, Sequence[str]],
    seed: int = SPLIT_SEED,
    train_per_class: int = TRAIN_PER_CLASS,
    val_per_class: int = VAL_PER_CLASS,
) -> list[Row]:
    """主划分。usable = {类别名: 该类可用 relpath 列表}（顺序无关，内部先排序）。

    一个 random.Random(seed) 实例贯穿全部类别；按 apple→pear 的顺序逐类
    rng.sample(可用列表, len(可用列表)) 取全排列，前 train_per_class 张 train、
    接着 val_per_class 张 val、其余 test。返回的行按 relpath 字典序升序。
    """
    if train_per_class < 1 or val_per_class < 0:
        raise ValueError(f"train_per_class / val_per_class 非法：{train_per_class} / {val_per_class}")
    rng = random.Random(seed)
    rows: list[Row] = []
    for label, name in enumerate(LABELS):
        rels = sorted(usable.get(name, ()))
        if len(rels) < train_per_class + val_per_class:
            raise ValueError(
                f"{name} 可用图片 {len(rels)} 张 < 训练 {train_per_class} + 验证 {val_per_class}"
            )
        for rank, rel in enumerate(rng.sample(rels, len(rels))):
            if rank < train_per_class:
                part = "train"
            elif rank < train_per_class + val_per_class:
                part = "val"
            else:
                part = "test"
            rows.append(Row(rel, label, part))
    rows.sort(key=lambda row: row.relpath)
    return rows


def derive_scan_rows(
    main_rows: Sequence[Row],
    n: int,
    train_per_class: int = TRAIN_PER_CLASS,
    extra_per_class: int = N50_EXTRA_PER_CLASS,
) -> list[Row]:
    """由主划分推出档位 n 的扫描清单：行数、行序与主划分相同，只有 split 列可能不同。

    n <  每类训练数：每类训练 = 主划分训练集按 relpath 升序的前 n 张，其余每类 (训练数 - n) 张标 unused；
    n == 每类训练数：与主划分相同（n40）；
    n >  每类训练数：每类训练 = 主划分训练集全部 + 主划分测试集按 relpath 升序的前 (n - 训练数) 张
                     （须等于 extra_per_class），这些图同时从测试集去掉；验证集不变（n50）。
    """
    if n < 1:
        raise ValueError(f"n 必须 >= 1，收到 {n}")
    train_by_label: dict[int, list[str]] = defaultdict(list)
    test_by_label: dict[int, list[str]] = defaultdict(list)
    labels: set[int] = set()
    for row in main_rows:  # main_rows 已按 relpath 升序，所以各组内也是升序
        labels.add(row.label)
        if row.split == "train":
            train_by_label[row.label].append(row.relpath)
        elif row.split == "test":
            test_by_label[row.label].append(row.relpath)
    changed: dict[str, str] = {}
    if n < train_per_class:
        for label in sorted(labels):
            for rel in train_by_label.get(label, [])[n:]:
                changed[rel] = UNUSED
    elif n > train_per_class:
        extra = n - train_per_class
        if extra != extra_per_class:
            raise ValueError(f"n = {n} 比每类训练数多 {extra} 张，与 extra_per_class = {extra_per_class} 不符")
        for label in sorted(labels):  # 测试集为空的类别也要走到，不能静默跳过
            rels = test_by_label.get(label, [])
            if len(rels) < extra:
                raise ValueError(
                    f"{LABELS[label]} 的测试集只有 {len(rels)} 张，补不出 n{n} 训练集所需的 {extra} 张"
                )
            for rel in rels[:extra]:
                changed[rel] = "train"
    return [Row(row.relpath, row.label, changed.get(row.relpath, row.split)) for row in main_rows]


def check_manifests(
    manifests: Mapping[int | None, Sequence[Row]],
    train_per_class: int = TRAIN_PER_CLASS,
    val_per_class: int = VAL_PER_CLASS,
) -> list[str]:
    """落盘前的自检（返回问题列表，空列表 = 通过）。

    - 主划分：train / val / test 两两无交集；每类训练 = train_per_class、验证 = val_per_class。
    - 每份扫描清单：与主划分行数、行序相同；验证集逐行相同；各集合两两无交集；
      每类训练 = n；n <= 训练数时测试集与主划分相同，n > 训练数时测试集 = 主划分测试集 - 补入训练的图。
    """
    problems: list[str] = []

    def by_split(rows: Sequence[Row], part: str) -> set[str]:
        return {row.relpath for row in rows if row.split == part}

    def per_class(rows: Sequence[Row], part: str) -> dict[int, int]:
        counts: dict[int, int] = defaultdict(int)
        for row in rows:
            if row.split == part:
                counts[row.label] += 1
        return counts

    main_rows = list(manifests[None])
    main_keys = [(row.relpath, row.label) for row in main_rows]
    main_sets = {part: by_split(main_rows, part) for part in SPLITS}
    if len(main_sets["train"]) + len(main_sets["val"]) + len(main_sets["test"]) != len(main_rows):
        problems.append("主划分含 train / val / test 之外的取值")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = main_sets[a] & main_sets[b]
        if overlap:
            problems.append(f"主划分 {a} 与 {b} 有 {len(overlap)} 张交集")
    for label, name in enumerate(LABELS):
        n_train = per_class(main_rows, "train").get(label, 0)
        n_val = per_class(main_rows, "val").get(label, 0)
        if n_train != train_per_class or n_val != val_per_class:
            problems.append(f"主划分 {name}：训练 {n_train} / 验证 {n_val}，应为 {train_per_class} / {val_per_class}")

    for n, rows in manifests.items():
        if n is None:
            continue
        tag = f"n{n}"
        rows = list(rows)
        if [(row.relpath, row.label) for row in rows] != main_keys:
            problems.append(f"{tag}：行数或行序与主划分不同")
        if any(row.split not in ALL_SPLIT_VALUES for row in rows):
            problems.append(f"{tag}：含非法 split 取值")
        sets = {part: by_split(rows, part) for part in SPLITS}
        parts = [part for part in SPLITS if sets[part]]
        for i, a in enumerate(parts):
            for b in parts[i + 1 :]:
                if sets[a] & sets[b]:
                    problems.append(f"{tag}：{a} 与 {b} 有交集")
        if sets["val"] != main_sets["val"]:
            problems.append(f"{tag}：验证集与主划分不同")
        for label, name in enumerate(LABELS):
            n_train = per_class(rows, "train").get(label, 0)
            if n_train != n:
                problems.append(f"{tag}：{name} 训练 {n_train} 张，应为 {n}")
        if n <= train_per_class:
            if sets["test"] != main_sets["test"]:
                problems.append(f"{tag}：测试集与主划分不同")
            if sets["train"] - main_sets["train"]:
                problems.append(f"{tag}：训练集含主划分训练集之外的图")
        else:
            moved = sets["train"] - main_sets["train"]
            if not main_sets["train"] <= sets["train"]:
                problems.append(f"{tag}：训练集缺少主划分训练集里的图")
            if not moved <= main_sets["test"]:
                problems.append(f"{tag}：补入训练的图不在主划分测试集里")
            if not sets["test"] <= main_sets["test"]:
                problems.append(f"{tag}：测试集含主划分测试集之外的图")
            if moved != main_sets["test"] - sets["test"]:
                problems.append(f"{tag}：测试集 != 主划分测试集 - 补入训练的图")
    return problems


# ---------------------------------------------------------------- 入口


def _summary(manifests: Mapping[int | None, Sequence[Row]], excluded: Mapping[str, str]) -> str:
    lines = [
        f"[make_splits] 重复图：剔除 {len(excluded)} 张；划分可用 {len(manifests[None])} 张"
    ]
    for label, name in enumerate(LABELS):
        counts = {part: 0 for part in SPLITS}
        for row in manifests[None]:
            if row.label == label:
                counts[row.split] += 1
        lines.append(
            f"[make_splits]   {name}: 可用 {sum(counts.values())}"
            f" / train {counts['train']} / val {counts['val']} / test {counts['test']}"
        )
    parts = ["[make_splits] 已写出 data/splits/" + split_filename()]
    for n, rows in manifests.items():
        if n is None:
            continue
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[row.split] += 1
        extra = f"，unused {counts[UNUSED]}" if counts[UNUSED] else ""
        parts.append(f"{split_filename(n)}（train {counts['train']} / test {counts['test']}{extra}）")
    return lines + ["    " + p for p in parts]


def main(argv: list[str] | None = None) -> int:
    """读原始目录与重复图清单 → 算四份划分 → 落盘。纯逻辑都在上面的函数里。"""
    parser = argparse.ArgumentParser(
        prog="python -m src.a_data.make_splits",
        description="生成主划分 split_v1.csv 与三份扫描清单 split_n{30,40,50}_v1.csv（清单落盘即冻结）",
    )
    parser.add_argument(
        "--force", action="store_true", help="目标文件已存在时仍覆盖（默认拒绝：清单落盘即冻结）"
    )
    args = parser.parse_args(argv)

    targets = {n: split_path(n) for n in (None, *SCAN_NS)}
    existing = [path.name for path in targets.values() if path.exists()]
    if existing and not args.force:
        print(
            "[make_splits] 拒绝覆盖：清单落盘即冻结。已存在 "
            + "、".join(existing)
            + "。确需重新生成请加 --force（已依赖旧清单的指标都要重跑；正式改口径应升版本号并在 docs/04 登记）",
            file=sys.stderr,
        )
        return 1

    try:
        samples = scan_available(data_root())
        pairs = read_duplicate_pairs(DUPLICATES_CSV)
        excluded = choose_exclusions((sample.relpath for sample in samples), pairs)
        usable = usable_by_class(samples, excluded)
        main_rows = split_rows(usable)
        manifests: dict[int | None, list[Row]] = {None: main_rows}
        for n in SCAN_NS:
            manifests[n] = derive_scan_rows(main_rows, n)
        problems = check_manifests(manifests)
        if problems:
            raise ValueError("落盘前自检未通过：\n  " + "\n  ".join(problems))
    except (OSError, ValueError) as exc:
        print(f"[make_splits] 失败：{exc}", file=sys.stderr)
        return 1

    for n, rows in manifests.items():
        write_rows(targets[n], rows)
    print("\n".join(_summary(manifests, excluded)))
    if existing:
        print(f"[make_splits] 注意：--force 已覆盖 {len(existing)} 份已冻结的清单，依赖旧清单的指标需要重跑")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
