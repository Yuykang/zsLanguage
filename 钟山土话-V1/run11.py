"""在脚本所在目录按原词单位计算书面标注覆盖。"""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def units(text):
    # 保留拉丁串边界，只拆已有校对依据的 manyi。
    return re.findall(r"[a-züǜ]+|[一-鿿]", text.replace("manyi", "man yi"))


def main():
    rows = read("Run11-记音草表.csv")
    source = read("词典与发音校对.csv")
    assert len(rows) == len(source) == len({r["原写"] for r in rows}) > 0
    mapping = {}
    sounds = set()
    for r, ref in zip(rows, source):
        assert (r["原写"], r["原记音"], r["原调注"]) == (
            ref["原写"], ref["实际读音"], ref["声调或连读"])
        labels = r["拆音"].split()
        sounds.update(x for x in labels if "." in x)
        keys = r["其他写法"].split()
        if r["原写"] != "mē dáng":
            keys.append(r["原写"])
        for key in keys:
            tokens = tuple(units(key))
            assert len(labels) == len(tokens) or key == "莫要"
            mapping[tokens] = labels
    # 组句观察.md 中额外确认的单字
    mapping[("菜",)] = ["tʰ.œː4"]
    mapping[("边",)] = ["b.in2"]
    for part in (0, 1):
        print(sorted({x[:-1].split(".")[part] for x in sounds}))
    print("成分可拆、调号已记的词条", sum(
        all("." in x and x[-1].isdigit() for x in r["拆音"].split()) for r in rows))
    missing, unsure = Counter(), Counter()
    total = 0
    output = []
    for row in read("原词索引.csv"):
        text = row["去注原词"]
        seq = units(text)
        total += len(seq)
        gaps, review, trace = [], [], []
        i = 0
        while i < len(seq):
            for size in (3, 2, 1):
                key = tuple(seq[i:i+size])
                if len(key) != size or key not in mapping:
                    continue
                if key == ("莫", "要") and i and seq[i-1] == "要":
                    continue
                if key == ("尔",) and (not i or seq[i-1] != "瞬"):
                    continue
                labels = mapping[key]
                break
            else:
                size, key, labels = 1, (seq[i],), ["?"]
            if key == ("个",) and seq[i+1:i+2] in (["种"], ["间"]):
                labels = ["g.e3"]
            for token, label in zip(key, labels):
                if label == "?":
                    gaps.append(token)
                elif "?" in label or label.startswith("@") or token == "ge":
                    review.append(token)
            trace.append("".join(key) + "=" + " ".join(labels))
            i += size
        missing.update(gaps)
        unsure.update(review)
        output.append([row["录音编号"], text, len(seq), len(gaps), " ".join(gaps),
                       " ".join(review), " / ".join(trace)])
    assert len(output) == 46
    with (ROOT / "Run11-逐句.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["编号", "原词", "单位数", "缺数", "缺音", "待核", "逐段候选"])
        w.writerows(output)
    print(total, sum(missing.values()), sum(unsure.values()))
    print(missing.most_common(18), unsure)


if __name__ == "__main__":
    main()
