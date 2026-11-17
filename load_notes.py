"""Read lecture notes (JSON) and transcripts (SRT) into one docs.jsonl.

Every record keeps where it came from (course, date, time in the recording),
so later answers can cite "course · date · time". The source folder is only
read, never written.

Usage:
    python load_notes.py
    python load_notes.py --kinds note,keypoint,qa --out docs-notes-only.jsonl
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

DEFAULT_SRC = r"..\lecture-notes"  # the lecture-notes pipeline folder; pass --src for another one
ALL_KINDS = ["note", "keypoint", "qa", "transcript"]
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CODE_RE = re.compile(r"^[A-Za-z]{2,}\d{3,}[A-Za-z]?$")
SRT_TIME_RE = re.compile(
    r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})")
SKIP_MARK = "_备份"


def parse_time(s):
    """'MM:SS' or 'H:MM:SS' -> seconds (int). Returns None if it can't parse."""
    if not isinstance(s, str):
        return None
    parts = s.strip().split(":")
    if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts):
        return None
    nums = [int(p) for p in parts]
    if len(nums) == 2:
        nums = [0] + nums
    h, m, sec = nums
    return h * 3600 + m * 60 + sec


def format_time(sec):
    """Seconds -> 'MM:SS', or 'H:MM:SS' when an hour or longer."""
    if sec is None:
        return ""
    sec = int(sec)
    h, rest = divmod(sec, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def course_code(course):
    """'COMP5712M Machine Learning' -> 'COMP5712M'; no code -> first 12 letters."""
    first = course.split()[0] if course.split() else course
    if CODE_RE.match(first):
        return first.upper()
    letters = re.sub(r"[\W_]+", "", course)
    return letters[:12] or "UNKNOWN"


def find_lectures(src):
    """Pair note JSONs and SRTs by (course, date). Skips any path containing _备份."""
    src = Path(src)
    lectures = {}
    for sub, pattern, key in (("笔记", "*.json", "notes"), ("录音稿", "*.srt", "srts")):
        root = src / sub
        if not root.is_dir():
            print(f"[提示] 没找到文件夹：{root}")
            continue
        for f in sorted(root.glob(f"*/*/{pattern}")):
            rel = f.relative_to(src)
            if any(SKIP_MARK in part for part in rel.parts):
                continue
            course, date = f.parent.parent.name, f.parent.name
            if not DATE_RE.match(date):
                continue
            lec = lectures.setdefault((course, date), {"notes": [], "srts": []})
            lec[key].append(f)
    return dict(sorted(lectures.items(), key=lambda kv: (kv[0][1], kv[0][0])))


def split_sections(md):
    """Split Markdown on '## ' headings -> [(heading, body)]. Text before the first heading is kept too."""
    sections, title, buf = [], "（开头）", []
    for line in md.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((title, "\n".join(buf).strip()))
            title, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((title, "\n".join(buf).strip()))
    return sections


def pad(s, width):
    """Left-align s to a display width (Chinese characters count as 2)."""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return s + " " * max(width - w, 1)


def make_record(kind, course, date, text, file, t=None, t_end=None, section=None):
    return {"id": None, "kind": kind, "course": course, "date": date, "t": t,
            "t_end": t_end, "section": section, "text": text, "file": file}


def read_note_json(path, course, date, src="."):
    """One note JSON -> records for note sections, key points and Q&A."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    file = str(Path(path).relative_to(src)) if src else str(path)
    out = []
    for heading, body in split_sections(data.get("notes") or ""):
        out.append(make_record("note", course, date, f"{heading}\n{body}", file, section=heading))
    for kp in data.get("keyPoints") or []:
        text = (kp.get("text") or "").strip()
        if text:
            out.append(make_record("keypoint", course, date, text, file, t=parse_time(kp.get("t"))))
    for qa in data.get("qa") or []:
        q, a = (qa.get("q") or "").strip(), (qa.get("a") or "").strip()
        if q or a:
            out.append(make_record("qa", course, date, f"问：{q}\n答：{a}", file, t=parse_time(qa.get("t"))))
    return out


def read_srt(path, course, date, src="."):
    """One SRT -> one record per subtitle, with start/end seconds."""
    raw = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    file = str(Path(path).relative_to(src)) if src else str(path)
    out = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [x.strip() for x in block.split("\n") if x.strip()]
        for i, line in enumerate(lines):
            m = SRT_TIME_RE.search(line)
            if not m:
                continue
            g = [int(x) for x in m.groups()]
            start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
            end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
            text = " ".join(lines[i + 1:])
            if text:
                out.append(make_record("transcript", course, date, text, file,
                                       t=int(start), t_end=int(round(end))))
            break
    return out


def main():
    ap = argparse.ArgumentParser(description="Read lecture notes + transcripts into docs.jsonl")
    ap.add_argument("--src", default=DEFAULT_SRC, help="课堂笔记 folder (read only)")
    ap.add_argument("--kinds", default=",".join(ALL_KINDS),
                    help="comma list from: note,keypoint,qa,transcript")
    ap.add_argument("--out", default="docs.jsonl")
    args = ap.parse_args()

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    bad = [k for k in kinds if k not in ALL_KINDS]
    if bad:
        sys.exit(f"--kinds 里有不认识的：{bad}，只能用 {ALL_KINDS}")
    src = Path(args.src).resolve()
    if not src.is_dir():
        sys.exit(f"找不到课堂笔记文件夹：{src}")
    out_path = Path(args.out).resolve()
    if src in out_path.parents:
        sys.exit(f"--out 不能写进课堂笔记文件夹：{out_path}")

    lectures = find_lectures(src)
    if not lectures:
        sys.exit("一节课也没找到，检查 --src 是不是课堂笔记文件夹")

    records = []
    print(pad("课程", 16) + pad("日期", 12) + "笔记小节  要点  问答  转写    字数")
    for (course, date), files in lectures.items():
        recs = []
        for f in files["notes"]:
            recs += read_note_json(f, course, date, src)
        for f in files["srts"]:
            recs += read_srt(f, course, date, src)
        recs = [r for r in recs if r["kind"] in kinds]
        code = course_code(course)
        n = Counter()
        for r in recs:
            n[r["kind"]] += 1
            r["id"] = f"{code}@{date}#{r['kind'][0]}{n[r['kind']]}"
        chars = sum(len(r["text"]) for r in recs)
        print(pad(code, 16) + pad(date, 12) + f"{n['note']:>8}{n['keypoint']:>6}{n['qa']:>6}"
              f"{n['transcript']:>6}{chars:>8}")
        if not files["notes"]:
            print(f"   ↳ 这节课只有转写稿，没有笔记 JSON")
        if not files["srts"]:
            print(f"   ↳ 这节课只有笔记，没有转写稿")
        records += recs

    with open(out_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = Counter(r["kind"] for r in records)
    print(f"\n一共 {len(lectures)} 节课、{len(records)} 条：" +
          "，".join(f"{k} {total[k]}" for k in kinds))
    print(f"已写入 {out_path}\n\n每类一条示例：")
    for k in kinds:
        r = next((x for x in records if x["kind"] == k), None)
        if r:
            text = r["text"].replace("\n", " / ")
            print(f"  [{k}] {r['id']}  t={format_time(r['t']) or '-'}  {text[:60]}")


if __name__ == "__main__":
    main()
