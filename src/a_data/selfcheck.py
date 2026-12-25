"""A-6：自检脚本 → logs/a_selfcheck_v1.log（角色 A）。

关口 G1 的 9 条断言（docs/03 交接单 A-6）。每条断言一个函数，返回 (ok, 描述)；每条独立，失败不中断，
记录原因后继续下一条。9 条全过退出码 0，否则 1。

 1  主划分三集合文件级无交集            split_v1.csv：train / val / test 两两无交集；relpath 唯一；split 只取
                                       train / val / test；label 与类别目录名符合冻结映射；文件都存在
 2  每类训练数落在 30–50（本配置为 40）  从清单数每类 train == 40；load_split('train') 与清单训练行逐行一致
 3  坏图数 = 0                          scan_available 把全部原图各完整解码一次；再用 PIL 完整解码 data/augmented/
                                       下的全部增强图
 4  重复图已处理且有记录                 duplicates_v1.csv 与 audit_v1.md 存在且格式正确；对全部图对做并查集，每组至多
                                       1 张进入主划分且是文件名最小的一张；主划分内 SHA-256 两两不同；
                                       清单行数 = 原始 .jpg 数 − 剔除数
 5  增强只作用于训练集                   val / test 全是原图且不在三份增强清单里；三份清单各 800 行、全部 train、
                                       每个（训练原图, k）恰好一张；load_train('both') = 200 + 800
 6  同种子重复生成划分，结果完全一致      在内存里重算四份清单（不写盘），与磁盘上的文件比较（比较前把 CRLF 归一化）
 7  扫描清单                            n30 / n40 的验证集、测试集与主划分逐行一致；n50 的验证集一致、测试集 =
                                       主划分测试集 − 补入训练的 50 张；n40 与主划分内容相同；n30 的 unused 行
 8  桩与真实实现逐个同名比对签名          inspect.signature：参数名、顺序、种类、默认值、注解、返回注解
 9  评测器能用桩模型产出字段齐全的指标    用 stubs.StubModel 跑两组，核对返回值与落盘 json 的 23 个字段（docs/02 第 1 节）

运行（项目根目录）：python -m src.a_data.selfcheck

约定：
- 日志 logs/a_selfcheck_v1.log 每次运行整体重写（UTF-8、LF），内容与控制台输出相同。首行带本次运行的时间戳，
  所以别人重跑会得到内容不同的文件：不要把重跑产生的日志提交进来，除非结论变了（通过的条数不同）。
- 只读：不写 data/ 下的任何文件，不动原始数据。第 9 条用环境变量 FRUIT17_OUT_ROOT 把评测器的输出根指到
  临时目录，并临时替换 evaluator.build_model；结束后恢复现场，并确认仓库的 results/、configs/、logs/ 下
  没有新增文件（本脚本自己的日志除外）。
- 日志与控制台输出不写本机绝对路径（临时目录的路径也不写）。
- 读清单用本文件里的独立读取函数，不复用 make_splits.read_rows，清单的错不会被读取函数的同一个错掩盖。
"""

import contextlib
import csv
import hashlib
import importlib
import inspect
import io
import json
import os
import platform
import re
import sys
import tempfile
import typing
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime
from itertools import combinations
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import PIL
import yaml
from PIL import Image

from ..interfaces import _common, data_api, eval_api, stubs
from . import augment, evaluator, loader, make_splits

LOG_PATH = _common.PROJECT_ROOT / "logs" / "a_selfcheck_v1.log"   # 每次运行整体重写
LOG_REL = "logs/a_selfcheck_v1.log"
OUT_FOLDERS = ("results", "configs", "logs")   # 第 9 条运行前后比对文件清单的三个目录
TRAIN_RANGE = (30, 50)                         # 第 2 条：每类训练数的合法区间
TRAIN_PER_CLASS = make_splits.TRAIN_PER_CLASS  # 40：本配置的每类训练数
VAL_PER_CLASS = make_splits.VAL_PER_CLASS      # 30
N50_EXTRA = make_splits.N50_EXTRA_PER_CLASS    # n50：每类从主划分测试集补入训练集的张数
SCAN_N = make_splits.SCAN_NS                   # (30, 40, 50)
SPLITS = make_splits.SPLITS                    # ("train", "val", "test")
UNUSED = make_splits.UNUSED
RAW_SUBDIR = make_splits.RAW_SUBDIR            # 原图目录（相对数据根）：fruits
LABELS = _common.LABELS                        # 标签映射（docs/00 第 6.1 节，冻结）：下标即标签
LABEL_TO_INDEX = _common.LABEL_TO_INDEX
N_TRAIN_ORIG = len(LABELS) * TRAIN_PER_CLASS   # 200：主划分的训练原图
N_VAL = len(LABELS) * VAL_PER_CLASS            # 150
AUG_K = augment.K                              # 每张训练原图生成的增强图张数（k = 1..4）
AUG_ROWS = N_TRAIN_ORIG * AUG_K                # 800：每份增强清单的行数
DUP_TYPES = ("exact", "near")                  # duplicates_v1.csv 的 type 取值
SHARED_TYPES = ("Sample", "SplitName", "AugStrategy")  # 第 8 条：必须是 _common 里同一对象的三个名字
DATA_FUNCS = ("label_names", "load_split", "load_image", "load_train")  # 第 8 条：data_api 对 stubs
EVAL_FUNCS = ("build_model", "run_experiment", "summarize")           # 第 8 条：eval_api 对 stubs（docs/01 第 4 节规则 2 的 7 个同名函数）
HINT_SPLITS = "数据包未就绪：先运行 python -m src.a_data.make_splits"
HINT_AUG = "数据包未就绪：先运行 python -m src.a_data.augment"

# 第 9 条的两组桩冒烟：(route, aug, seed, tag, load_train 的 strategy, 是否由本脚本预写 config)
STUB_RUNS = (
    ("cnn", "noaug", 101, "", "none", False),
    ("siftsvm", "aug", 202, "geo", "geo", True),
)

# docs/02 第 1 节的 23 个字段，顺序即指标文件里的顺序
METRIC_FIELDS = (
    "schema_version",
    "route",
    "aug",
    "tag",
    "seed",
    "split_version",
    "config",
    "env",
    "is_stub",
    "n_train",
    "n_val",
    "n_test",
    "train_acc",
    "val_acc",
    "test_acc",
    "train_time_s",
    "infer_ms_per_img",
    "peak_rss_mb",
    "params",
    "epochs",
    "hardware",
    "threads",
    "timestamp",
)

TITLES = (
    "主划分三集合文件级无交集",
    "每类训练数落在 30–50（本配置为 40）",
    "坏图数 = 0",
    "重复图已处理且有记录",
    "增强只作用于训练集",
    "同种子重复生成划分，结果完全一致",
    "扫描清单",
    "桩与真实实现逐个同名比对签名",
    "评测器能用桩模型产出字段齐全的指标",
)

Row = make_splits.Row
Sample = _common.Sample
_ABS_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/][^\s\"'；;：）)，,]+")   # 兜底：其余的盘符绝对路径
_ORIGINALS: list[Sample] | None = None   # scan_available 的结果缓存：全部原图只完整解码一次，后面几条复用


# ---------------------------------------------------------------- 通用工具


def _originals() -> list[Sample]:
    """全部原图（未去重，按 relpath 升序）。第一次调用时各完整解码一次并缓存；有坏图时抛 ValueError。"""
    global _ORIGINALS
    if _ORIGINALS is None:
        _ORIGINALS = make_splits.scan_available(_common.data_root())
    return _ORIGINALS


def _rel(path: Path) -> str:
    """相对项目根的正斜杠路径，只在提示信息里用。"""
    try:
        return path.relative_to(_common.PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _read_manifest(path: Path, hint: str) -> list[Row]:
    """独立读一份清单 CSV（列 relpath,label,split），不复用 make_splits.read_rows。

    结构不对直接抛 ValueError；返回按 relpath 升序的行。hint 是文件缺失时提示的生成命令。
    只做结构校验（表头、三列、label 是范围内的整数、split 取值合法、relpath 唯一且是正斜杠相对路径），
    各条断言再各自核对内容。
    """
    if not path.is_file():
        raise FileNotFoundError(f"找不到清单 {_rel(path)}（{hint}）")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != list(make_splits.CSV_HEADER):
            raise ValueError(f"{path.name} 的表头应为 {','.join(make_splits.CSV_HEADER)}，收到 {header}")
        rows: list[Row] = []
        for lineno, item in enumerate(reader, start=2):
            if len(item) != 3:
                raise ValueError(f"{path.name} 第 {lineno} 行应为 3 列，收到 {len(item)} 列")
            relpath, label_text, split = item
            try:
                label = int(label_text)
            except ValueError as exc:
                raise ValueError(f"{path.name} 第 {lineno} 行的 label 不是整数：{label_text!r}") from exc
            if not 0 <= label < len(LABELS):
                raise ValueError(f"{path.name} 第 {lineno} 行的 label 超出范围：{label}")
            if split not in make_splits.ALL_SPLIT_VALUES:
                raise ValueError(f"{path.name} 第 {lineno} 行的 split 非法：{split!r}")
            if not relpath or "\\" in relpath or relpath.startswith("/"):
                raise ValueError(
                    f"{path.name} 第 {lineno} 行的 relpath 必须是非空的相对路径且用正斜杠：{relpath!r}"
                )
            rows.append(Row(relpath, label, split))
    rels = [row.relpath for row in rows]
    if len(set(rels)) != len(rels):
        dup = sorted({rel for rel in rels if rels.count(rel) > 1})
        raise ValueError(f"{path.name} 有重复的 relpath：{dup[:5]}")
    rows.sort(key=lambda row: row.relpath)
    return rows


def _read_text(path: Path) -> str:
    """按 UTF-8 读文本，并把 \\r\\n 统一成 \\n。

    仓库设置了 core.autocrlf=true，别人检出时文本文件是 CRLF；比较内容时不能因此判失败。
    """
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _of(rows: list[Row], part: str) -> list[Row]:
    """清单里 split == part 的行（已按 relpath 升序）。"""
    return [row for row in rows if row.split == part]


def _keys(rows: Iterable[Row]) -> list[tuple[str, int]]:
    """行的 (relpath, label) 序列，用于「逐行一致」的比较。"""
    return [(row.relpath, row.label) for row in rows]


def _file_name_key(relpath: str) -> tuple[str, str]:
    """「文件名最小」的排序键：文件名字典序，同名按 relpath 升序（规则同 audit.py / make_splits.py）。"""
    return (PurePosixPath(relpath).name, relpath)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _union_groups(pairs: Iterable[tuple[str, str]]) -> list[list[str]]:
    """对全部图对做并查集，返回成员数 >= 2 的组（组内与组间都按 relpath 升序）。"""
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
    return sorted((sorted(members) for members in groups.values() if len(members) > 1), key=lambda m: m[0])


def _problems_text(problems: list[str], limit: int = 4) -> str:
    """把问题列表压成一句：最多列 limit 条，其余只报个数。"""
    shown = "；".join(problems[:limit])
    more = len(problems) - limit
    return shown + (f"（共 {len(problems)} 处，只列前 {limit} 处）" if more > 0 else "")


def _first_diff(expected: str, actual: str) -> str:
    """两段文本的第一处不同（行号 + 两边的该行内容），没有不同行时报行数。"""
    exp_lines, act_lines = expected.split("\n"), actual.split("\n")
    for lineno, (x, y) in enumerate(zip(exp_lines, act_lines), start=1):
        if x != y:
            return f"第 {lineno} 行：重算 {x!r}，磁盘 {y!r}"
    return f"行数：重算 {len(exp_lines)}，磁盘 {len(act_lines)}"


def _scrub(text: str) -> str:
    """把本机绝对路径换成占位符——日志是产物，不写本机路径。

    已知的三个根（项目目录、数据根、系统临时目录）按大小写与斜杠方向不敏感替换；其余盘符绝对路径整体替换。
    """
    for base, placeholder in (
        (_common.PROJECT_ROOT, "<项目目录>"),
        (_common.data_root(), "<数据根>"),
        (Path(tempfile.gettempdir()), "<临时目录>"),
    ):
        pattern = re.escape(str(base)).replace(re.escape(os.sep), "[\\\\/]")
        if pattern:
            text = re.sub(pattern, placeholder, text, flags=re.IGNORECASE)
    return _ABS_PATH_RE.sub("<绝对路径>", text)


def _print(line: str) -> None:
    """控制台编不了某些字符时换成 ? 再写一次，整行不至于丢失（同 evaluator._Tee 的处理）。"""
    try:
        print(line)
        return
    except UnicodeEncodeError:
        pass
    encoding = sys.stdout.encoding or "utf-8"
    print(line.encode(encoding, "replace").decode(encoding, "replace"))


def _env_line() -> str:
    """日志第二行：环境串。torch 取不到记 missing，不让自检崩掉。"""
    try:
        torch_version = importlib.import_module("torch").__version__
    except Exception:  # noqa: BLE001 - 环境串只做记录
        torch_version = "missing"
    return (
        f"[selfcheck] 环境 Python {platform.python_version()} / numpy {np.__version__} / "
        f"opencv {cv2.__version__} / torch {torch_version} / Pillow {PIL.__version__}"
    )


# ---------------------------------------------------------------- 第 1 条


def check_split_disjoint() -> tuple[bool, str]:
    """1. 主划分三集合文件级无交集；relpath 唯一、split 只取 train / val / test、label 与类别目录名相符、文件都在。"""
    rows = _read_manifest(make_splits.split_path(), HINT_SPLITS)
    members: dict[str, list[str]] = {part: [] for part in SPLITS}
    problems: list[str] = []
    for row in rows:
        if row.split == UNUSED:
            problems.append(f"{row.relpath} 的 split 为 unused（主划分里不应出现）")
            continue
        members[row.split].append(row.relpath)
        parts = PurePosixPath(row.relpath).parts
        cls = parts[1] if len(parts) == 3 and parts[0] == RAW_SUBDIR else None
        if cls not in LABEL_TO_INDEX:
            problems.append(f"{row.relpath} 不是原图路径（应为 {RAW_SUBDIR}/<类别>/<文件>.jpg）")
        elif row.label != LABEL_TO_INDEX[cls]:
            problems.append(
                f"{row.relpath} 的 label={row.label} 与类别目录 {cls} 的冻结映射（{LABEL_TO_INDEX[cls]}）不符"
            )
        if not (_common.data_root() / row.relpath).is_file():
            problems.append(f"{row.relpath} 不存在")
    for a, b in combinations(SPLITS, 2):
        overlap = sorted(set(members[a]) & set(members[b]))
        if overlap:
            problems.append(f"{a} 与 {b} 有 {len(overlap)} 张交集，例如 {overlap[:3]}")
    counts = " / ".join(f"{part} {len(members[part])}" for part in SPLITS)
    if problems:
        return False, f"{_problems_text(problems)}\n{counts}"
    return True, counts


# ---------------------------------------------------------------- 第 2 条


def check_train_per_class() -> tuple[bool, str]:
    """2. 每类训练数 == 40（区间 30–50）；load_split('train') 与清单的训练行逐行一致（按 relpath 升序）。"""
    rows = _read_manifest(make_splits.split_path(), HINT_SPLITS)
    train_rows = _of(rows, "train")
    counts = Counter(row.label for row in train_rows)
    problems: list[str] = []
    for label, name in enumerate(LABELS):
        n = counts.get(label, 0)
        if not TRAIN_RANGE[0] <= n <= TRAIN_RANGE[1]:
            problems.append(f"{name} 训练 {n} 张，不在 {TRAIN_RANGE[0]}–{TRAIN_RANGE[1]}")
        elif n != TRAIN_PER_CLASS:
            problems.append(f"{name} 训练 {n} 张，本配置应为 {TRAIN_PER_CLASS}")
    try:
        loaded = data_api.load_split("train")
    except Exception as exc:  # noqa: BLE001 - 加载失败只记录
        problems.append(f"load_split('train') 失败：{type(exc).__name__}: {exc}")
    else:
        expected = [Sample(row.relpath, row.label) for row in train_rows]
        if loaded != expected:
            first = next(
                (i for i, (got, want) in enumerate(zip(loaded, expected)) if got != want),
                min(len(loaded), len(expected)),
            )
            problems.append(
                f"load_split('train') 与清单训练行不逐行一致（长度 {len(loaded)} / {len(expected)}，"
                f"首个不同在第 {first + 1} 行）"
            )
    detail = " / ".join(f"{name} {counts.get(label, 0)}" for label, name in enumerate(LABELS))
    if problems:
        return False, f"{_problems_text(problems)}\n{detail}"
    return True, detail


# ---------------------------------------------------------------- 第 3 条


def check_no_bad_images() -> tuple[bool, str]:
    """3. 坏图数 = 0：scan_available 把全部原图各完整解码一次（有坏图会抛异常）；增强图数量须等于
    三份清单的期望（3 × 800 = 2400 张）、每条清单 relpath 的文件都存在，再逐张用 PIL 完整解码。"""
    problems: list[str] = []
    n_original = 0
    try:
        n_original = len(_originals())
    except (OSError, ValueError) as exc:
        problems.append(f"原图：{exc}")
    aug_dir = loader.augmented_dir()
    aug_images = (
        sorted(p for p in aug_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".jpg")
        if aug_dir.is_dir()
        else []
    )
    expected_count = len(augment.STRATEGIES) * AUG_ROWS  # 3 × 800 = 2400
    if len(aug_images) != expected_count:
        problems.append(
            f"增强图 {len(aug_images)} 张，应为 {expected_count} 张（{len(augment.STRATEGIES)} 份清单 × {AUG_ROWS} 行）"
        )
    missing: list[str] = []
    for strategy in augment.STRATEGIES:
        manifest = loader.aug_manifest_path(strategy)
        try:
            rows = _read_manifest(manifest, HINT_AUG)
        except (OSError, ValueError) as exc:
            problems.append(f"增强清单：{exc}")
            continue
        if len(rows) != AUG_ROWS:
            problems.append(f"{manifest.name} 有 {len(rows)} 行，应为 {AUG_ROWS} 行")
        for row in rows:
            if not (_common.data_root() / row.relpath).is_file():
                missing.append(row.relpath)
    if missing:
        problems.append(f"三份增强清单里有 {len(missing)} 条 relpath 的文件不存在，例如 {missing[:3]}")
    bad: list[str] = []
    for path in aug_images:
        try:
            with Image.open(path) as im:
                im.load()
        except Exception as exc:  # noqa: BLE001 - 任何解码失败都算坏图，只记录
            bad.append(f"{path.relative_to(aug_dir).as_posix()}（{type(exc).__name__}）")
    if bad:
        problems.append(f"增强图有 {len(bad)} 张无法解码：{'、'.join(bad[:5])}")
    if problems:
        return False, _problems_text(problems)
    return True, f"原图 {n_original} 张 / 增强图 {len(aug_images)} 张（三份清单各 {AUG_ROWS} 条，文件齐全），全部完整解码"


# ---------------------------------------------------------------- 第 4 条


def check_duplicates_handled() -> tuple[bool, str]:
    """4. 重复图已处理且有记录：(a) 两份审计产物存在且格式正确；(b) 并查集分组后每组至多 1 张进入主划分、
    且是文件名最小的一张；(c) 主划分内 SHA-256 两两不同；(d) 报出对数、组数、剔除数，并核对行数。"""
    problems: list[str] = []
    dup_csv = make_splits.DUPLICATES_CSV
    audit_md = dup_csv.parent / "audit_v1.md"
    # (a)
    if not audit_md.is_file() or audit_md.stat().st_size == 0:
        problems.append(f"缺少 {_rel(audit_md)}（或为空）")
    pairs: list[tuple[str, str, str]] = []
    bad_rows = 0
    bad_types: Counter = Counter()
    if not dup_csv.is_file():
        problems.append(f"缺少 {_rel(dup_csv)}")
    else:
        with dup_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header != list(make_splits.DUPLICATES_HEADER):
                problems.append(
                    f"{dup_csv.name} 的表头应为 {','.join(make_splits.DUPLICATES_HEADER)}，收到 {header}"
                )
            for item in reader:
                if len(item) != 4 or not item[0] or not item[1] or item[0] == item[1]:
                    bad_rows += 1
                    continue
                if item[2] not in DUP_TYPES:
                    bad_types[item[2]] += 1
                pairs.append((item[0], item[1], item[2]))
    if bad_rows:
        problems.append(f"{dup_csv.name} 有 {bad_rows} 行不是「两个不同的 relpath,type,score」")
    if bad_types:
        problems.append(f"{dup_csv.name} 的 type 出现 exact / near 之外的取值：{dict(bad_types)}")
    n_exact = sum(1 for pair in pairs if pair[2] == "exact")
    n_near = sum(1 for pair in pairs if pair[2] == "near")
    groups = _union_groups((a, b) for a, b, _ in pairs)
    excluded = sum(len(group) - 1 for group in groups)
    summary = f"exact {n_exact} 对 / near {n_near} 对 / {len(groups)} 组 / 剔除 {excluded} 张"
    balance = ""  # (d) 的等式；主划分或原图读不出来时留空，不给出没核对过的数
    try:
        rows = _read_manifest(make_splits.split_path(), HINT_SPLITS)
        n_rows = len(rows)
        listed = {row.relpath for row in rows}
        # (b)
        for group in groups:
            present = [rel for rel in group if rel in listed]
            keep = min(group, key=_file_name_key)
            if len(present) > 1:
                problems.append(f"同一组重复图有多张进入主划分：{present[:3]}")
            elif present and present[0] != keep:
                problems.append(f"组内保留的不是文件名最小的一张：主划分里是 {present[0]}，应为 {keep}")
        # (c)
        by_hash: dict[str, list[str]] = defaultdict(list)
        for rel in sorted(listed):
            by_hash[_sha256(_common.data_root() / rel)].append(rel)
        same_hash = [rels for rels in by_hash.values() if len(rels) > 1]
        if same_hash:
            problems.append(f"主划分里有 {len(same_hash)} 组文件的 SHA-256 相同，例如 {same_hash[0][:3]}")
        # (d)
        n_original = len(_originals())
        if n_rows != n_original - excluded:
            problems.append(
                f"主划分 {n_rows} 行 ≠ 原始 .jpg {n_original} 个 − 剔除 {excluded} 张（= {n_original - excluded}）"
            )
        balance = f"主划分 {n_rows} 行 = 原始 .jpg {n_original} 个 − 剔除 {excluded} 张"
    except (OSError, ValueError) as exc:
        problems.append(f"{type(exc).__name__}: {exc}")
    if problems:
        return False, f"{_problems_text(problems)}\n{summary}" + (f"；{balance}" if balance else "")
    return True, f"{summary}\n{balance}；每组至多 1 张进入主划分且是文件名最小的一张；主划分内 SHA-256 两两不同"


# ---------------------------------------------------------------- 第 5 条


def check_aug_train_only() -> tuple[bool, str]:
    """5. 增强只作用于训练集：val / test 全是原图且不在三份增强清单里；三份清单各 800 行、全部 train、
    每个（训练原图, k = 1..4）恰好一张、原图都在主划分 train 里；load_train('both') = 200 + 800 且不含 val / test。"""
    main_rows = _read_manifest(make_splits.split_path(), HINT_SPLITS)
    train_rows = _of(main_rows, "train")
    held_out = [row for row in main_rows if row.split in ("val", "test")]
    held_rels = {row.relpath for row in held_out}
    problems: list[str] = []
    raw_prefix = f"{RAW_SUBDIR}/"
    not_original = [row.relpath for row in held_out if not row.relpath.startswith(raw_prefix)]
    if not_original:
        problems.append(
            f"val / test 里有 {len(not_original)} 行不是原图（应以 {raw_prefix} 开头），例如 {not_original[:3]}"
        )
    project_name = _common.PROJECT_ROOT.name
    aug_rels: dict[str, set[str]] = {}
    for strategy in augment.STRATEGIES:
        path = loader.aug_manifest_path(strategy)
        try:
            aug_rows = _read_manifest(path, HINT_AUG)
        except (OSError, ValueError) as exc:
            problems.append(f"{type(exc).__name__}: {exc}")
            continue
        aug_rels[strategy] = {row.relpath for row in aug_rows}
        if len(aug_rows) != AUG_ROWS:
            problems.append(f"{path.name} 有 {len(aug_rows)} 行，应为 {N_TRAIN_ORIG} × {AUG_K} = {AUG_ROWS}")
        non_train = [row.relpath for row in aug_rows if row.split != "train"]
        if non_train:
            problems.append(f"{path.name} 有 {len(non_train)} 行的 split 不是 train，例如 {non_train[:3]}")
        # 每个（训练原图, k）恰好一张：按 augment.aug_relpath 的命名规则算出应有的全部路径，再与清单逐行对
        expected: dict[str, int] = {}  # 增强图路径 -> 原图的 label
        for row in train_rows:
            filename = PurePosixPath(row.relpath).name
            for k in range(1, AUG_K + 1):
                expected[augment.aug_relpath(project_name, strategy, LABELS[row.label], filename, k)] = row.label
        label_of = {row.relpath: row.label for row in aug_rows}
        unknown = sorted(rel for rel in label_of if rel not in expected)
        missing = sorted(rel for rel in expected if rel not in label_of)
        wrong_label = sorted(rel for rel in label_of if rel in expected and label_of[rel] != expected[rel])
        if unknown:
            problems.append(
                f"{path.name} 有 {len(unknown)} 行对不上主划分训练原图的增强图（路径、类别目录或命名不符），"
                f"例如 {unknown[:2]}"
            )
        if missing:
            problems.append(f"{path.name} 缺 {len(missing)} 张应有的增强图（每个（训练原图, k）恰好一张）")
        if wrong_label:
            problems.append(f"{path.name} 有 {len(wrong_label)} 行的 label 与原图不符，例如 {wrong_label[:2]}")
    all_aug: set[str] = set().union(*aug_rels.values()) if aug_rels else set()
    leaked = sorted(rel for rel in held_rels if rel in all_aug)
    if leaked:
        problems.append(f"val / test 里有 {len(leaked)} 张出现在增强清单中，例如 {leaked[:3]}")
    try:
        both = data_api.load_train("both")
    except Exception as exc:  # noqa: BLE001 - 加载失败只记录
        problems.append(f"load_train('both') 失败：{type(exc).__name__}: {exc}")
    else:
        both_rels = [sample.relpath for sample in both]
        if len(both) != N_TRAIN_ORIG + AUG_ROWS:
            problems.append(
                f"load_train('both') 返回 {len(both)} 张，应为 {N_TRAIN_ORIG} + {AUG_ROWS} = {N_TRAIN_ORIG + AUG_ROWS}"
            )
        if set(both_rels) != {row.relpath for row in train_rows} | aug_rels.get("both", set()):
            problems.append("load_train('both') 不等于 主划分训练原图 ∪ both_v1.csv")
        in_val_test = sorted(set(both_rels) & held_rels)
        if in_val_test:
            problems.append(f"load_train('both') 里有 {len(in_val_test)} 张 val / test 的图，例如 {in_val_test[:3]}")
    detail = (
        f"val / test 共 {len(held_rels)} 张，全是原图且不在增强清单里；三份清单各 {AUG_ROWS} 行、全部 train；"
        f"load_train('both') {N_TRAIN_ORIG} + {AUG_ROWS} = {N_TRAIN_ORIG + AUG_ROWS} 张"
    )
    if problems:
        return False, _problems_text(problems)
    return True, detail


# ---------------------------------------------------------------- 第 6 条


def check_split_reproducible() -> tuple[bool, str]:
    """6. 同种子重复生成划分，结果完全一致：在内存里按 make_splits 的纯函数重算四份清单（不写盘），
    渲染成文本后与磁盘上的文件比较；比较前把磁盘内容的 \\r\\n 统一成 \\n。"""
    samples = _originals()
    pairs = make_splits.read_duplicate_pairs(make_splits.DUPLICATES_CSV)
    excluded = make_splits.choose_exclusions((sample.relpath for sample in samples), pairs)
    usable = make_splits.usable_by_class(samples, excluded)
    main_rows = make_splits.split_rows(usable)
    manifests: dict[int | None, list[Row]] = {None: main_rows}
    for n in SCAN_N:
        manifests[n] = make_splits.derive_scan_rows(main_rows, n)
    missing = [make_splits.split_filename(n) for n in manifests if not make_splits.split_path(n).is_file()]
    if missing:
        return False, f"缺少清单：{'、'.join(missing)}（{HINT_SPLITS}）"
    problems: list[str] = []
    for n, rows in manifests.items():
        path = make_splits.split_path(n)
        expected = make_splits.render_csv(rows)
        actual = _read_text(path)
        if actual != expected:
            problems.append(f"{path.name} 与内存重算的结果不同（{_first_diff(expected, actual)}）")
    names = "、".join(make_splits.split_filename(n) for n in manifests)
    if problems:
        return False, _problems_text(problems)
    return True, f"{names} 与内存重算的结果逐字节相同；比较前已把 CRLF 归一化，全程未写盘"


# ---------------------------------------------------------------- 第 7 条


def check_scan_manifests() -> tuple[bool, str]:
    """7. 扫描清单：n30 / n40 的验证集、测试集与主划分逐行一致；n50 的验证集逐行一致、测试集 = 主划分测试集 −
    补入 n50 训练集的 50 张（每类按 relpath 升序取前 10）；n40 与主划分内容相同；n30 的 unused 行恰好是主划分
    训练集每类按 relpath 升序的后 10 张。"""
    main_path = make_splits.split_path()
    main_rows = _read_manifest(main_path, HINT_SPLITS)
    paths = {n: make_splits.split_path(n) for n in SCAN_N}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        return False, f"缺少清单：{'、'.join(missing)}（{HINT_SPLITS}）"
    scan = {n: _read_manifest(path, HINT_SPLITS) for n, path in paths.items()}
    main_train, main_val, main_test = (_of(main_rows, part) for part in SPLITS)
    problems: list[str] = []

    def by_class(rows: list[Row]) -> dict[int, list[str]]:
        grouped: dict[int, list[str]] = defaultdict(list)
        for row in rows:
            grouped[row.label].append(row.relpath)  # rows 已按 relpath 升序
        return grouped

    for n in SCAN_N[:2]:  # n30 / n40：验证集、测试集与主划分逐行一致
        for part, main_part in (("val", main_val), ("test", main_test)):
            if _keys(_of(scan[n], part)) != _keys(main_part):
                problems.append(f"n{n} 的 {part} 集与主划分不逐行一致")
    # n50：验证集逐行一致；测试集 = 主划分测试集 − 补入训练的 50 张
    n30, n50 = scan[SCAN_N[0]], scan[SCAN_N[2]]
    n50_train, n50_val, n50_test = (_of(n50, part) for part in SPLITS)
    if _keys(n50_val) != _keys(main_val):
        problems.append("n50 的 val 集与主划分不逐行一致")
    moved: set[str] = set()
    for label, name in enumerate(LABELS):
        rels = by_class(main_test).get(label, [])
        if len(rels) < N50_EXTRA:
            problems.append(f"{name} 的主划分测试集只有 {len(rels)} 张，补不出 n50 训练集所需的 {N50_EXTRA} 张")
        moved.update(rels[:N50_EXTRA])
    n_moved = len(LABELS) * N50_EXTRA
    if _keys(n50_test) != [key for key in _keys(main_test) if key[0] not in moved]:
        problems.append(f"n50 的 test 集 ≠ 主划分测试集 − 补入训练的 {n_moved} 张（每类按 relpath 升序的前 {N50_EXTRA} 张）")
    expected_train = sorted(set(_keys(main_train)) | {key for key in _keys(main_test) if key[0] in moved})
    if sorted(_keys(n50_train)) != expected_train:
        problems.append(f"n50 的 train 集 ≠ 主划分训练集 ∪ 补入的 {n_moved} 张")
    if _read_text(paths[SCAN_N[1]]) != _read_text(main_path):
        problems.append("split_n40_v1.csv 与 split_v1.csv 内容不同（比较前已把 CRLF 归一化）")
    # n30：unused 行恰好是主划分训练集每类按 relpath 升序的后 (40 − 30) 张
    n = SCAN_N[0]
    tail = TRAIN_PER_CLASS - n
    expected_unused = {(rel, label) for label, rels in by_class(main_train).items() for rel in rels[n:]}
    unused_keys = set(_keys(_of(n30, UNUSED)))
    if unused_keys != expected_unused:
        problems.append(f"n{n} 的 unused 行不是主划分训练集每类按 relpath 升序的后 {tail} 张")
    if set(_keys(_of(n30, "train"))) != set(_keys(main_train)) - expected_unused:
        problems.append(f"n{n} 的 train 集 ≠ 主划分训练集 − unused")
    elsewhere = [f"n{m}" for m in SCAN_N[1:] if any(row.split == UNUSED for row in scan[m])]
    if elsewhere:
        problems.append(f"unused 只应出现在 split_n{n}_v1.csv，但 {'、'.join(elsewhere)} 的清单里也有")
    if problems:
        return False, _problems_text(problems)
    return True, (
        f"n30 / n40 的验证集、测试集与主划分逐行一致；n50 的验证集一致、测试集 {len(n50_test)} = "
        f"{len(main_test)} − {n_moved}；n30 的 unused {len(unused_keys)} 行；split_n40_v1.csv 与 split_v1.csv 内容相同"
    )


# ---------------------------------------------------------------- 第 8 条


def _signature_problems(name: str, real_fn, stub_fn) -> list[str]:
    """逐项比较两个同名函数的签名：参数名与顺序、种类、默认值、参数注解、返回注解。

    注解用 == 比较：list[Sample] 这类泛型别名每次求值都是新对象，不能用 is。
    """
    real_sig, stub_sig = inspect.signature(real_fn), inspect.signature(stub_fn)
    real_params, stub_params = list(real_sig.parameters.values()), list(stub_sig.parameters.values())
    if [p.name for p in real_params] != [p.name for p in stub_params]:
        return [f"{name}：参数名或顺序不同（真实实现 {real_sig}；桩 {stub_sig}）"]
    problems: list[str] = []
    for real_p, stub_p in zip(real_params, stub_params):
        if real_p.kind != stub_p.kind:
            problems.append(f"{name}：参数 {real_p.name} 的种类不同（{real_p.kind.name} 对 {stub_p.kind.name}）")
        if real_p.default != stub_p.default:
            problems.append(f"{name}：参数 {real_p.name} 的默认值不同（{real_p.default!r} 对 {stub_p.default!r}）")
        if real_p.annotation != stub_p.annotation:
            problems.append(f"{name}：参数 {real_p.name} 的注解不同（{real_p.annotation} 对 {stub_p.annotation}）")
    if real_sig.return_annotation != stub_sig.return_annotation:
        problems.append(
            f"{name}：返回注解不同（{real_sig.return_annotation} 对 {stub_sig.return_annotation}）"
        )
    return problems


def _flatten_annotation(annotation) -> list:
    """注解对象本身及其全部实参（如 list[Sample] 的 Sample）。"""
    found = [annotation]
    for arg in typing.get_args(annotation):
        found.extend(_flatten_annotation(arg))
    return found


def _annotation_identity_problems(label: str, fn) -> list[str]:
    """注解里出现的 Sample / SplitName / AugStrategy 必须就是 _common 里的那三个对象。
    与 _common 的对象「相等但不是同一个」也算问题——Literal 用 == 比不出两个各自定义的 SplitName。"""
    problems: list[str] = []
    sig = inspect.signature(fn)
    for annotation in [sig.return_annotation, *(p.annotation for p in sig.parameters.values())]:
        for obj in _flatten_annotation(annotation):
            for name in SHARED_TYPES:
                ref = getattr(_common, name)
                try:
                    equal = bool(obj == ref)
                except Exception:  # noqa: BLE001 - 比不了就当作不相等
                    equal = False
                if equal and obj is not ref:
                    problems.append(f"{label} 的注解里的 {name} 不是 _common.{name} 的同一对象")
    return problems


def check_signatures() -> tuple[bool, str]:
    """8. 桩与真实实现逐个同名比对签名（docs/01 第 4 节规则 2 的 7 个函数）：data_api 对 stubs 的
    label_names / load_split / load_image / load_train，eval_api 对 stubs 的 build_model / run_experiment /
    summarize；并确认 Sample / SplitName / AugStrategy 是 _common 的同一对象。"""
    problems: list[str] = []
    compared = 0
    for real_mod, label, names in ((data_api, "data_api", DATA_FUNCS), (eval_api, "eval_api", EVAL_FUNCS)):
        for name in names:
            real_fn, stub_fn = getattr(real_mod, name, None), getattr(stubs, name, None)
            if real_fn is None or stub_fn is None:
                problems.append(f"{label}.{name} 或 stubs.{name} 缺失")
                continue
            compared += 1
            problems.extend(_signature_problems(name, real_fn, stub_fn))
            problems.extend(_annotation_identity_problems(f"{label}.{name}", real_fn))
            problems.extend(_annotation_identity_problems(f"stubs.{name}", stub_fn))
    for name in SHARED_TYPES:
        for mod, label in ((data_api, "data_api"), (stubs, "stubs")):
            if getattr(mod, name, None) is not getattr(_common, name):
                problems.append(f"{label}.{name} 不是 _common.{name} 的同一对象")
    if problems:
        return False, _problems_text(problems)
    return True, (
        f"{compared} 个函数的参数名、顺序、种类、默认值、注解、返回注解一致；"
        f"{' / '.join(SHARED_TYPES)} 是 _common 里的同一对象"
    )


# ---------------------------------------------------------------- 第 9 条


def _snapshot_output_files() -> set[str]:
    """仓库 results/、configs/、logs/ 下的文件清单（相对项目根的正斜杠路径）。"""
    found: set[str] = set()
    for folder in OUT_FOLDERS:
        base = _common.PROJECT_ROOT / folder
        if base.is_dir():
            found.update(
                path.relative_to(_common.PROJECT_ROOT).as_posix() for path in base.rglob("*") if path.is_file()
            )
    return found


def _metric_problems(label: str, payload, run: tuple, name: str, counts: dict[str, int]) -> list[str]:
    """核对一份指标（返回值或落盘 json）：23 个字段及顺序、固定取值、三项计时 / 内存 > 0、三个样本数。"""
    route, aug, seed, tag = run[:4]
    if not isinstance(payload, dict):
        return [f"{label}：不是字典（{type(payload).__name__}）"]
    keys = list(payload)
    if keys != list(METRIC_FIELDS):
        missing = [key for key in METRIC_FIELDS if key not in keys]
        extra = [key for key in keys if key not in METRIC_FIELDS]
        if missing or extra:
            where = f"缺 {missing}；多 {extra}"
        else:
            first = next(i for i, (got, want) in enumerate(zip(keys, METRIC_FIELDS)) if got != want)
            where = f"字段集合相同但顺序不同（第 {first + 1} 个是 {keys[first]}，应为 {METRIC_FIELDS[first]}）"
        return [
            f"{label}：{len(keys)} 个字段，与 docs/02 第 1 节的 {len(METRIC_FIELDS)} 个字段不一致：{where}"
        ]
    problems: list[str] = []
    for key, want in (
        ("schema_version", 2),
        ("route", route),
        ("aug", aug),
        ("tag", tag),
        ("seed", seed),
        ("split_version", "v1"),
        ("config", f"configs/{name}.yaml"),
        ("hardware", "cpu"),
        ("threads", 4),
    ):
        if payload[key] != want:
            problems.append(f"{label}：{key}={payload[key]!r}，应为 {want!r}")
    if payload["is_stub"] is not True:
        problems.append(f"{label}：is_stub={payload['is_stub']!r}，应为 True")
    for key in ("train_time_s", "infer_ms_per_img", "peak_rss_mb"):
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            problems.append(f"{label}：{key}={value!r}，应 > 0")
    for key in ("n_train", "n_val", "n_test"):
        if payload[key] != counts[key]:
            problems.append(f"{label}：{key}={payload[key]!r}，应为 {counts[key]}")
    return problems


def _run_stub_experiment(tmp_dir: Path, run: tuple) -> list[str]:
    """用桩模型跑一组 run_experiment（输出根已指向 tmp_dir），返回问题列表。"""
    route, aug, seed, tag, strategy, write_config = run
    name = f"{route}_{aug}_s{seed}" + (f"_{tag}" if tag else "")
    problems: list[str] = []
    config_path = None
    if write_config:  # 第二组：本脚本预写 config（五个必需键），评测器只校验、不回写
        config_path = tmp_dir / "configs" / f"{name}.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            yaml.safe_dump(
                {"route": route, "aug": aug, "seed": seed, "tag": tag, "split_version": "v1"}, sort_keys=False
            ),
            encoding="utf-8",
            newline="\n",
        )
    out, err = io.StringIO(), io.StringIO()
    try:
        # 评测器运行期间会把 stdout / stderr 换成同时写日志的 tee：这里接住控制台这一路，不混进自检的输出
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            metrics = eval_api.run_experiment(route, aug, seed, tag, config_path=config_path)
    except Exception as exc:  # noqa: BLE001 - 失败只记录
        tail = " | ".join(line for line in (out.getvalue() + err.getvalue()).splitlines() if line.strip())[-300:]
        message = f"{name}：run_experiment 抛出 {type(exc).__name__}: {exc}"
        return [message + (f"；评测器输出末尾：{tail}" if tail else "")]
    try:
        n_train = len(data_api.load_train(strategy))
        n_val = len(data_api.load_split("val"))
        n_test = len(data_api.load_split("test"))
    except Exception as exc:  # noqa: BLE001 - 取不到期望样本数就报出来
        return [f"{name}：取期望样本数失败：{type(exc).__name__}: {exc}"]
    want_train = N_TRAIN_ORIG + AUG_ROWS if strategy != "none" else N_TRAIN_ORIG
    if n_train != want_train:
        problems.append(f"{name}：load_train({strategy!r}) 返回 {n_train} 张，应为 {want_train}")
    if n_val != N_VAL:
        problems.append(f"{name}：load_split('val') 返回 {n_val} 张，应为 {N_VAL}")
    counts = {"n_train": n_train, "n_val": n_val, "n_test": n_test}
    json_path = tmp_dir / "results" / "metrics" / f"{name}.json"
    log_path = tmp_dir / "logs" / f"{name}.log"
    if not json_path.is_file():
        problems.append(f"{name}：没有落盘 results/metrics/{name}.json")
    else:
        on_disk = json.loads(json_path.read_text(encoding="utf-8"))
        problems.extend(_metric_problems(f"{name} 返回值", metrics, run, name, counts))
        problems.extend(_metric_problems(f"{name} 落盘 json", on_disk, run, name, counts))
    if not log_path.is_file():
        problems.append(f"{name}：没有落盘 logs/{name}.log")
    else:
        text = log_path.read_text(encoding="utf-8")
        if not any("REPRO_OK" in line or "REPRO_FAIL" in line for line in text.splitlines()):
            problems.append(f"{name}：日志 logs/{name}.log 里没有 REPRO_OK / REPRO_FAIL 行")
    return problems


def check_evaluator_stub() -> tuple[bool, str]:
    """9. 评测器能用桩模型产出字段齐全的指标：输出根指到临时目录、build_model 换成返回 StubModel 的函数，
    跑两组（cnn/noaug/s101 不传 config_path；siftsvm/aug/s202/geo 预写 config），核对返回值与落盘 json 的
    23 个字段、固定取值、样本数与日志；最后确认仓库的 results/、configs/、logs/ 下没有新增文件。"""
    problems: list[str] = []
    before = _snapshot_output_files()
    saved_env = os.environ.get(_common.OUT_ROOT_ENV)
    real_build_model = evaluator.build_model

    def stub_build_model(route: str, config: dict | None = None):
        """临时的 build_model：不看 route，一律返回桩模型（config 原样传入）。"""
        return stubs.StubModel(config)

    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_dir = Path(tmp)
            os.environ[_common.OUT_ROOT_ENV] = tmp
            evaluator.build_model = stub_build_model
            for run in STUB_RUNS:
                problems.extend(_run_stub_experiment(tmp_dir, run))
    except Exception as exc:  # noqa: BLE001 - 任何失败都要走到 finally 恢复现场
        problems.append(f"{type(exc).__name__}: {exc}")
    finally:
        evaluator.build_model = real_build_model
        if saved_env is None:
            os.environ.pop(_common.OUT_ROOT_ENV, None)
        else:
            os.environ[_common.OUT_ROOT_ENV] = saved_env
        leaked = sorted(_snapshot_output_files() - before - {LOG_REL})
        if leaked:
            problems.append(f"运行期间仓库的 results/、configs/、logs/ 下出现了新文件：{'、'.join(leaked[:6])}")
    if problems:
        return False, _problems_text(problems)
    runs = "、".join(
        f"{route}/{aug}/s{seed}" + (f"/{tag}" if tag else "") for route, aug, seed, tag, _, _ in STUB_RUNS
    )
    return True, (
        f"两组 {runs}：返回值与落盘 json 各 {len(METRIC_FIELDS)} 个字段且顺序一致；"
        "仓库 results/、configs/、logs/ 无新增文件"
    )


CHECKS = (
    check_split_disjoint,
    check_train_per_class,
    check_no_bad_images,
    check_duplicates_handled,
    check_aug_train_only,
    check_split_reproducible,
    check_scan_manifests,
    check_signatures,
    check_evaluator_stub,
)

if len(METRIC_FIELDS) != 23 or len(CHECKS) != 9 or len(TITLES) != 9:  # 常量写错时导入即报错
    raise RuntimeError("selfcheck 的常量有误：METRIC_FIELDS 应为 23 个字段，CHECKS / TITLES 应各为 9 项")


# ---------------------------------------------------------------- 调度


def _run_check(fn) -> tuple[bool, str]:
    """跑一条断言：失败不中断。被调代码打印到 stdout / stderr 的内容最多带 3 行进描述（控制台与日志保持一致）。"""
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            ok, detail = fn()
    except Exception as exc:  # noqa: BLE001 - 每条断言独立，失败只记录原因
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    echoed = [line for line in (out.getvalue() + err.getvalue()).splitlines() if line.strip()]
    if echoed:
        detail = "\n".join([detail, *(f"输出：{line}" for line in echoed[:3])])
        if len(echoed) > 3:
            detail += f"\n输出：另有 {len(echoed) - 3} 行"
    return bool(ok), str(detail)


def main() -> int:
    """依次跑 9 条断言，把同一份行列表写进日志（整体重写）并打印到控制台。9 条全过返回 0，否则 1。"""
    started = datetime.now().astimezone()
    lines = [
        f"[selfcheck] {started.isoformat(timespec='seconds')} 开始于 {_common.PROJECT_ROOT.name}",
        _env_line(),
    ]
    pad = " " * 10  # 让补充信息行对齐到标题那一列（「 ok   1/9 」与「 FAIL 1/9 」都是 10 个字符）
    passed = 0
    for index, (fn, title) in enumerate(zip(CHECKS, TITLES), start=1):
        ok, detail = _run_check(fn)
        first, *extra = detail.split("\n")
        if ok:
            passed += 1
            lines.append(f"[selfcheck] ok   {index}/9 {title}（{first}）")
        else:
            lines.append(f"[selfcheck] FAIL {index}/9 {title}：{first}")
        lines.extend(f"[selfcheck]{pad}{text}" for text in extra)
    lines.append(f"[selfcheck] 通过 {passed}/9")
    lines = [_scrub(line) for line in lines]
    error = ""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    except OSError as exc:
        error = _scrub(f"[selfcheck] 日志写入失败：{type(exc).__name__}: {exc}")
    for line in lines:
        _print(line)
    if error:
        _print(error)
        return 1
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
