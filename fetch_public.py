"""Download the public demo lectures: MIT OpenCourseWare 6.0001 (Fall 2016) English captions.

The captions are the SRT files in the Internet Archive item MIT6.0001F16, published by MIT OCW
under CC BY-NC-SA (OCW states 4.0; the archive.org item metadata says 3.0). They are saved in the
same folder layout as the private lecture notes, so the rest of the pipeline runs unchanged:

    public_data/录音稿/MIT6001 Intro to CS and Programming in Python/2016-09-0N/lecture-0N.srt

The loader keys lectures on a date folder; the dates here are placeholders, 2016-09-0N = lecture N.
public_data/ is not committed; run this script to recreate it.

python fetch_public.py              lectures 1-3
python fetch_public.py --lectures 5
"""
import argparse
import urllib.request
from pathlib import Path

URL = "https://archive.org/download/MIT6.0001F16/MIT6_0001F16_Lecture_{n:02d}_300k.srt"
COURSE = "MIT6001 Intro to CS and Programming in Python"
TITLES = {1: "What is Computation?", 2: "Branching and Iteration",
          3: "String Manipulation, Guess and Check, Approximations, Bisection"}
SOURCE_NOTE = """# Public demo data

- Course: MIT 6.0001 Introduction to Computer Science and Programming in Python, Fall 2016,
  MIT OpenCourseWare, https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/
- Captions: Internet Archive item MIT6.0001F16, https://archive.org/download/MIT6.0001F16/
- Licence: CC BY-NC-SA 4.0 as stated by MIT OCW (https://ocw.mit.edu/pages/privacy-and-terms-of-use/);
  the archive.org item metadata lists CC BY-NC-SA 3.0.
- Date folders are placeholders: 2016-09-0N means lecture N.
"""


def fetch(n, root, force):
    folder = root / "录音稿" / COURSE / f"2016-09-{n:02d}"
    path = folder / f"lecture-{n:02d}.srt"
    if path.exists() and not force:
        print(f"第 {n} 讲已经有了，跳过：{path}")
        return
    req = urllib.request.Request(URL.format(n=n), headers={"User-Agent": "notes-rag-demo/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("utf-8-sig")
    if "-->" not in text:
        raise SystemExit(f"第 {n} 讲下载到的不是 SRT 字幕：{URL.format(n=n)}")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    cues = text.count("-->")
    print(f"第 {n} 讲 {TITLES.get(n, '')}：{cues} 条字幕，存到 {path}")


def main():
    ap = argparse.ArgumentParser(description="Download MIT OCW 6.0001 captions as public demo data")
    ap.add_argument("--lectures", type=int, default=3, help="download lectures 1..N (12 exist)")
    ap.add_argument("--out", default="public_data")
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = ap.parse_args()
    if not 1 <= args.lectures <= 12:
        raise SystemExit("--lectures 只能是 1 到 12")
    root = Path(args.out)
    for n in range(1, args.lectures + 1):
        fetch(n, root, args.force)
    (root / "SOURCE.md").write_text(SOURCE_NOTE, encoding="utf-8")
    print(f"\n下一步：python load_notes.py --src {args.out} --out public_docs.jsonl")


if __name__ == "__main__":
    main()
