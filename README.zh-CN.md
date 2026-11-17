# notes-rag

[English](README.md) | 中文

面向课堂录音的问答系统，回答带时间点出处：回答里的每一句话都注明依据的课程、日期和录音时间点，可以回到原始材料逐句核对。检索增强生成（RAG）直接建在 [lecture-notes](https://github.com/JPZ-Brady/lecture-notes) 流水线之上，没有使用 RAG 框架，并在 MIT OpenCourseWare 公开课上做了评测。

**主要结果：**在 30 道题的公开评测上，默认设置下 Hit@5 为 77%，回答正确率为 87%（由大模型判分）。在我自己的课堂笔记上，严格提示词对 10 道可回答的题拒答 0 道，对 10 道无法回答的题误答 1 道。

## 输出示例

评测运行（`sweep.py --judge`，默认设置，日志 `sweep_answers_w30_k5.jsonl`）中的两个回答，按日志原文照录：

```
Q15  What is the difference between a single equals sign and a double equals sign?
     A single equals sign is an assignment: it takes a value and assigns it to a variable.
     [MIT6001 2016-09-02 14:41] A double equals sign is a test for equality: it checks whether
     two values are the same and gives a Boolean, true or false. [MIT6001 2016-09-02 14:41]
     Using a single equals sign inside an if statement causes a syntax error, so you should use
     the double equals sign when checking equality. [MIT6001 2016-09-02 25:36]
     judge: correct (reference passage 14:44-15:02)

Q23  For s = 'abcdefgh', what does the slice s[3:6] return?
     The sources do not cover this. The closest is the lecture segment on indexing strings with
     square brackets [MIT6001 2016-09-03 04:43], which explains single-character indexing but
     not slicing.
     judge: incorrect (retrieval missed the passage at 08:31-09:14; the strict prompt refused
     instead of guessing "def")
```

- Q15（单等号与双等号的区别）：回答正确，每句话都附有出处。
- Q23（字符串切片 `s[3:6]` 的结果）：检索没有命中 08:31–09:14 这一段；严格提示词让模型明确表示资料中没有答案，而不是猜测 "def"，因此判为错误。

## 系统结构

```
课堂笔记 (JSON) + 字幕 (SRT)
        │  load_notes.py      每个笔记小节、要点、问答和每条字幕各成一条记录，
        ▼                     都保留 课程 · 日期 · 时间
   docs.jsonl
        │  build_index.py     字幕按 30 秒合并成一个窗口；长的笔记小节在句末切开；
        ▼                     用多语言 MiniLM 做向量
   index/ (chunks.json, embeddings.npy, meta.json)
        │  ask.py             按余弦相似度取前 k 个 → 补上前后相邻的 30 秒窗口
        ▼                     → Claude (claude-haiku-5-5) 只根据这些资料回答
   回答 + 每句话后面一个 [课程 日期 分:秒] 标签，由代码检查
```

设计决策：

- **检索用小块，生成用更宽的上下文。**检索以 30 秒的字幕窗口为单位；每个命中的窗口连同前后相邻的窗口一起交给模型。
- **回答只依据检索到的资料。**没有资料能直接回答时，模型必须明确说明，并指出最接近的资料。`refusal_eval.py` 同时统计两类错误：拒答了可回答的问题，以及回答了无法回答的问题。
- **出处由代码核对。**出处与检索到的资料对不上，或者回答既没有出处、也不是拒答，都会打印警告。
- **按时间重叠评分。**检索到的块来自正确的那一讲，且时间段与参考答案的时间段有重叠，即记为命中。这样不同大小的窗口可以在同一套题上比较。

## 评测

数据集：`eval_public.jsonl`，30 道题，出自 MIT 6.0001（2016 年秋季）第 1–3 讲，每题附参考答案及录音中对应的时间段。题目由 AI 助手根据字幕起草，未经人工逐题审核。

| 改动 | 窗口（秒） | k | Hit@1 | Hit@3 | Hit@k | 回答正确率 | 花费（美元） |
|---|---|---|---|---|---|---|---|
| 基线 | 30 | 5 | 53% | 73% | 77% | 87% | 0.0135 |
| 窗口 60 秒 | 60 | 5 | 57% | 73% | 93% | 93% | 0.0177 |
| 窗口 90 秒 | 90 | 5 | 43% | 57% | 70% | 100% | 0.0221 |
| k=3 | 30 | 3 | 53% | 73% | 73% | 83% | 0.0111 |
| k=8 | 30 | 8 | 53% | 73% | 87% | 90% | 0.0164 |

结论，以及默认设置仍为 30 秒窗口、k=5 的原因：

- 各设置之间只相差 30 题中的 1 到 4 题，样本量不足以判断优劣。
- 60 秒和 90 秒两行高估了检索效果。嵌入模型（多语言 MiniLM）最多读取 128 个 token，而 60 秒的块有 99%、90 秒的块有 98% 超过这一长度，实际只有每个窗口的开头被编码。它们的回答正确率更高，最可能的原因是每个块送给模型的原文更多（花费也高出 30%–60%），而不是检索更准确。
- k=8 将 Hit@k 提高到 87%，但 Hit@1 和 Hit@3 没有提升：相关段落被检索到了，只是排序靠后。
- 回答和判分使用同一个模型（claude-haiku-5-5），题目也未经人工审核，因此回答正确率只能作为近似参考。
- 在我自己的课堂笔记上，严格提示词对 10 道可回答的题拒答 0 道，对 10 道无法回答的题误答 1 道；较宽松的提示词对可回答的题拒答 2 道（`refusal_eval.py`）。

## 局限与后续工作

- 128 token 的嵌入长度上限同样影响我自己笔记中 56% 的块。下一步实验是换用输入窗口更长的嵌入模型，再重新运行 `sweep.py`。
- k=5 时，检索漏掉 30 题中的 7 题，其中包括字符串切片这类考察具体语法的题（Q23、Q24）。下一步可以尝试混合检索（BM25 + 向量）或重排序。
- 严格提示词可能过度拒答：在我自己笔记上的 3 题抽查中，有一题的答案就在笔记里，模型却拒答了。

## 快速开始

```powershell
python -m pip install -r requirements.txt

# 公开演示（不需要私有数据）
python fetch_public.py                                   # 下载 MIT OCW 6.0001 第 1-3 讲字幕
python load_notes.py --src public_data --out public_docs.jsonl
python build_index.py --docs public_docs.jsonl --index public_index
python search.py "what is a bisection search" --index public_index
python eval.py                                           # 检索命中率，不花钱
$env:ANTHROPIC_API_KEY = "..."
python ask.py --index public_index "What does a computer do?"
python eval.py --judge                                   # 回答正确率，花几美分
python sweep.py --judge                                  # 生成结果表（我运行一次花费 $0.08）

# 你自己的课（lecture-notes 流水线的输出）
python load_notes.py --src ..\lecture-notes
python build_index.py
python ask.py "your question"
python refusal_eval.py --compare
```

## 数据与隐私

- 私有课堂材料（笔记、字幕、由它们构建的索引、回答和题目列表）均通过 `.gitignore` 排除；仓库只包含代码和公开评测集。
- 每次提问都会把检索到的资料块发送给 Claude API。
- 公开演示数据：MIT OpenCourseWare 6.0001 Introduction to Computer Science and Programming in Python（2016 年秋季），字幕来自 Internet Archive 条目 `MIT6.0001F16`，由 MIT OCW 以 CC BY-NC-SA 4.0 许可发布。本仓库不转载这些数据，由 `fetch_public.py` 下载。`public_data/` 中的日期文件夹只是占位（2016-09-0N 表示第 N 讲）。

## 许可证

代码采用 MIT 许可证（见 [LICENSE](LICENSE)）。评测题目源自 CC BY-NC-SA 材料，按 CC BY-NC-SA 4.0 共享。
