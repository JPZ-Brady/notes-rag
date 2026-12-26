# notes-rag

[English](README.md) | 中文

[![tests](https://github.com/JPZ-Brady/notes-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/JPZ-Brady/notes-rag/actions/workflows/tests.yml)

面向课堂录音的问答系统，回答带时间点出处：提示词要求模型在每句话后面注明依据的课程、日期和录音时间点，方便回到原始材料核对；多数句子做到了，没标出处的句子由 `ask.py` 单独列出来。检索增强生成（RAG）直接建在 [lecture-notes](https://github.com/JPZ-Brady/lecture-notes) 流水线之上，没有使用 RAG 框架，并在 MIT OpenCourseWare 公开课上做了评测。

**主要结果：**在 30 道题的公开评测上，把原来只能读 128 个 token 的嵌入模型（多语言 MiniLM）换成 multilingual-e5-small（512 个 token）后，在同一批块、同一个提示词下，Hit@1 从 53% 升到 73%，回答正确率从 87% 升到 97%（由大模型判分，详见[下文](#检索关键词混合检索与更长输入的嵌入模型)）。e5-small 现在是默认模型；它是在这同一批 30 道题上选出来的，所以这些数字可能略偏乐观。在我自己课堂笔记的 20 道题这个小样本上，无论用哪个嵌入模型，严格提示词对 11 道可回答的题都没有拒答，对 9 道无法回答的题也都没有硬答（[局限](#局限与后续工作)）。

## 输出示例

以下回答按评测日志原文照录。Q15 和 Q23 的第一个回答来自第一次运行，用的是原来的 MiniLM；Q23 的第二个回答来自用 multilingual-e5-small 的判分运行（日志 [`logs/2026-12-07-judged/sweep_answers_w30_k5_multilingual-e5-small_dense.jsonl`](logs/2026-12-07-judged/sweep_answers_w30_k5_multilingual-e5-small_dense.jsonl)）：

```
Q15  What is the difference between a single equals sign and a double equals sign?
     A single equals sign is an assignment: it takes a value and assigns it to a variable.
     [MIT6001 2016-09-02 14:41] A double equals sign is a test for equality: it checks whether
     two values are the same and gives a Boolean, true or false. [MIT6001 2016-09-02 14:41]
     Using a single equals sign inside an if statement causes a syntax error, so you should use
     the double equals sign when checking equality. [MIT6001 2016-09-02 25:36]
     judge: correct (reference passage 14:44-15:02)

Q23  For s = 'abcdefgh', what does the slice s[3:6] return?
     MiniLM:
     The sources do not cover this. The closest is the lecture segment on indexing strings with
     square brackets [MIT6001 2016-09-03 04:43], which explains single-character indexing but
     not slicing.
     judge: incorrect (retrieval missed the passage at 08:31-09:14; the strict prompt refused
     instead of guessing "def")

     multilingual-e5-small:
     The slice `s[3:6]` returns `'def'`. It starts at index 3 (d), takes e and f, and stops
     before index 6, so g is not included [MIT6001 2016-09-03 08:31]. The lecture explains that
     the slice goes up to stop minus 1, so the character at position 6 is excluded
     [MIT6001 2016-09-03 08:31].
     judge: correct (both citations point into the reference passage 08:31-09:14)
```

- Q15（单等号与双等号的区别）：回答正确，每句话都附有出处。
- Q23（字符串切片 `s[3:6]` 的结果）：用 MiniLM 时检索没有命中 08:31–09:14 这一段，严格提示词让模型明确表示资料中没有答案，而不是猜测 "def"，因此判为错误；换成 e5-small 后检索命中，回答正确，两处出处都落在参考段落里。

## 系统结构

```
课堂笔记 (JSON) + 字幕 (SRT)
        │  load_notes.py      每个笔记小节、要点、问答和每条字幕各成一条记录，
        ▼                     都保留 课程 · 日期 · 时间
   docs.jsonl
        │  build_index.py     字幕按 30 秒合并成一个窗口；长的笔记小节在句末切开；
        ▼                     用 multilingual-e5-small 做向量
   index/ (chunks.json, embeddings.npy, meta.json)
        │  ask.py             按余弦相似度取前 k 个 → 补上前后相邻的 30 秒窗口
        ▼                     → Claude (claude-haiku-5-5) 只根据这些资料回答
   带 [课程 日期 分:秒] 标签的回答，标签由代码检查，没有标签的句子会列出来
```

设计决策：

- **检索用小块，生成用更宽的上下文。**检索以 30 秒的字幕窗口为单位；每个命中的窗口连同前后相邻的窗口一起交给模型。
- **回答只依据检索到的资料。**没有资料能直接回答时，模型必须明确说明，并指出最接近的资料。`refusal_eval.py` 同时统计两类错误：拒答了可回答的问题，以及回答了无法回答的问题。
- **出处由代码核对。**出处与检索到的资料对不上，或者回答既没有出处、也不是拒答，都会打印警告。这只能查出“标的资料是不是检索到的”，查不出“这段资料是否真的支持这句话”。
- **“每句都标出处”是对模型的要求，不是保证。**在 [`logs/2026-12-07-judged/`](logs/2026-12-07-judged/) 的 120 个判过分的回答里（30 道题 × 4 种检索设置），每个回答都至少有一处出处；283 句话里有 240 句（85%）自带出处（不算“资料里没有”这类句子），39 个回答里有没标出处的句子。没标的往往是开头那句简短的回答，出处标在后面展开的那句上，上面最后一个例子就是这样。`ask.py` 会在回答下面列出这些句子。句子按标点切分，所以这几个数是近似值。
- **按时间重叠评分。**检索到的块来自正确的那一讲，且时间段与参考答案的时间段有重叠，即记为命中。这样不同大小的窗口可以在同一套题上比较。
- **不用框架实现混合检索。**`bm25.py` 按关键词打分（中文切成相互重叠的两字片段，不需要分词器），再用倒数排名融合（RRF）合并关键词和向量两份排名，两种分数不必换算到同一尺度。`search.py`、`ask.py`、`eval.py` 都支持 `--mode dense | bm25 | hybrid`。

## 评测

数据集：`eval_public.jsonl`，30 道题，出自 MIT 6.0001（2016 年秋季）第 1–3 讲，每题附参考答案及录音中对应的时间段。题目由 AI 助手根据字幕起草，未经人工逐题审核。

第一轮实验（[`results.md`](results.md)）用的是原来的嵌入模型，多语言 MiniLM：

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
- 在我自己的课堂笔记上（`refusal_eval.py`，20 道题），无论用 MiniLM 还是 e5-small，严格提示词对 11 道可回答的题拒答 0 道，对 9 道无法回答的题硬答 0 道。题目最初是 10 道对 10 道：其中一道标为无法回答的题（作业迟交扣分）其实笔记里写了，每次运行也都作答了，所以这里的数字把它算作可回答。较宽松的提示词用 MiniLM 时被算作拒答 2 道可回答的题，用 e5-small 时为 0 道；但 MiniLM 那两个回答其实都根据笔记作答了，只是多说了一句笔记里没有更多信息，所以这个差别主要是措辞造成的。

### 检索：关键词、混合检索与更长输入的嵌入模型

2026-12-07 运行，同样 30 道题，k=5。命中率来自 `python sweep.py --group retrieval`（不调用 API，完整输出见 [`results-retrieval.md`](results-retrieval.md)）。之后用 `--judge` 重跑了其中 4 个设置，对每道题作答并判分（共 $0.053，输出见 [`results-retrieval-judged.md`](results-retrieval-judged.md)，每道题的回答和判分见 [`logs/2026-12-07-judged/`](logs/2026-12-07-judged/)），重跑的命中率与第一次完全一致。「被截断的块」指超过嵌入模型读取长度的块所占比例，这些块只有开头被编码。在同一份代码上重跑上面的窗口/k 实验，命中率也与原表完全一致。

| 改动 | 嵌入模型（最多读取） | 检索方式 | 被截断的块 | 窗口（秒） | Hit@1 | Hit@3 | Hit@5 | MRR | 回答正确率 |
|---|---|---|---|---|---|---|---|---|---|
| 基线 | MiniLM（128 token） | 向量 | 12% | 30 | 53% | 73% | 77% | 0.63 | 87% |
| 只用 BM25 | – | 关键词 | – | 30 | 53% | 87% | 90% | 0.68 | 未判分 |
| 混合检索 | MiniLM（128 token） | BM25 + 向量，RRF | 12% | 30 | 57% | 83% | 90% | 0.71 | 未判分 |
| **更长输入（新默认）** | multilingual-e5-small（512 token） | 向量 | 0% | 30 | **73%** | 87% | 87% | **0.79** | **97%** |
| 更长输入 | bge-m3（8192 token） | 向量 | 0% | 30 | 67% | 87% | 90% | 0.77 | 93% |
| 更长输入，60 秒窗口 | bge-m3（8192 token） | 向量 | 0% | 60 | 77% | 87% | 93% | 0.83 | 未判分 |
| 混合检索 | bge-m3（8192 token） | BM25 + 向量，RRF | 0% | 30 | 60% | 87% | 93% | 0.74 | **97%** |

结论：

- **检索变好，回答也跟着变好。**e5-small 答对 30 题中的 29 题，基线答对 26 题。多答对的 3 题（Q3 平方根的迭代公式，Q23、Q24 字符串切片）都是基线回答「资料中没有」的题；没有一道题是反过来的。在判分的 4 个设置里，所有判错的回答都表示资料没有覆盖这个问题或其要点，说明问题出在检索，而不在提示词。
- **瓶颈在嵌入模型。**在同样的 30 秒块上，multilingual-e5-small（1.18 亿参数，下载 0.47 GB）把正确段落排在第一位的题从 16 道增加到 22 道。它能读 512 个 token，没有块被截断。
- **课堂字幕很吃关键词。**只用 BM25 时 Hit@1 与基线持平，Hit@3、Hit@5 都更高。一部分原因在题目本身：题目是根据字幕起草的，会沿用老师的原话。
- **混合检索能补弱模型，补不了强模型。**配 MiniLM 时 MRR 从 0.63 升到 0.71，并找回了基线漏掉的切片题 Q23；配 bge-m3 时 Hit@5 从 90% 升到 93%，但 Hit@1 从 67% 降到 60%：等权融合会让关键词排名第一、却常常不对的块压过向量检索里正确的第一名。
- **60 秒那一行不算公平的胜出。**和第一张表一样，窗口越长越容易与参考时间段重叠。现在 bge-m3 能完整读入 60 秒的窗口，窗口大小应该改用回答正确率来定。
- **样本量。**一道题等于 3.3 个百分点。e5-small 与 bge-m3 在 Hit@1 上只差 2 题，回答正确率只差 1 题，属于噪声；与基线的差距（Hit@1 差 6 题，回答正确率差 3 题）是这里最明确的结论。
- **选模型和报成绩用的是同一批题。**默认模型是在这 30 道题上比较这 7 种设置后选出来的，所以 73% 和 97% 是「7 选 1」的成绩，可能略偏乐观。选定之后再写一组新题做留出集，才能得到无偏的数字。

**默认设置现在是 multilingual-e5-small + 向量检索。**它的回答正确率与 bge-m3 混合检索并列最高，在 30 秒窗口下 Hit@1 和 MRR 最高，不需要融合步骤，模型只有 0.47 GB（bge-m3 约 2.3 GB）。索引会在 `meta.json` 里记下建索引时用的模型，所以用 MiniLM 建好的旧索引照常可用；再运行一次 `build_index.py` 就会用 e5-small 重新编码。

### 重排序

交叉编码器（cross-encoder）把问题和一个块放在一起读，比较两个分别算出的向量更能判断是否相关，代价是每个候选都要跑一次模型。加 `--rerank 模型名` 后，第一阶段先取前 20 块，再由交叉编码器重新排序。2026-12-07 用 `python sweep.py --group rerank` 运行（只测检索，不调用 API，在 4 GB 显存的笔记本 GPU 上跑；完整输出见 [`results-rerank.md`](results-rerank.md)），e5-small，30 秒窗口，k=5：

| 改动 | 重排模型 | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| e5-small（默认） | – | 73% | 87% | 87% | 0.79 |
| 混合检索（BM25 + e5-small） | – | 57% | 87% | 90% | 0.71 |
| e5-small + 重排 | mmarco-mMiniLMv2（1.18 亿参数，0.47 GB） | 73% | 90% | 97% | 0.82 |
| e5-small + 重排 | bge-reranker-v2-m3（5.68 亿参数，2.3 GB） | **77%** | **93%** | **100%** | **0.86** |
| 混合检索 + 重排 | bge-reranker-v2-m3 | 77% | 93% | 97% | 0.86 |

- 用 bge-reranker-v2-m3 重排后，所有参考段落都进了前 5，包括之前的设置漏掉过的 Q29 和 Q30。和只用 e5-small 相比，Hit@5 多了 4 题、Hit@1 多了 1 题：提升是真的，但样本很小。
- 混合检索对 e5-small 没有帮助：和 bge-m3 一样，等权融合会把关键词匹配的块顶上来，Hit@1 从 73% 降到 57%；放在重排前面也没有额外好处。
- 在给重排后的回答判分之前，默认不开重排；它还要多下载 2.3 GB 模型。

## 局限与后续工作

- `refusal_eval.py` 只要回答里出现固定说法（「资料里没有」「The sources do not」）就算拒答，所以补一句「笔记里没有更多信息」的回答也会被算成拒答；改用 `eval.py` 那样的大模型判分会更可靠。11 道可回答的题里有 10 道来自笔记里的问答记录，而这些记录本身就在索引里，题目偏容易；无法回答的题是猜的。
- k=5 时 e5-small 仍漏掉 30 题中 4 题的参考段落。Q29 在判分的 4 个设置里都答错，Q30 在 bge-m3 下答错。已对照字幕核对过它们的参考时间段，标注无误（2035–2071 秒讲猜测值跳过 epsilon；2589–2601 秒讲 k = log2 N），所以是检索没找到。bge-reranker-v2-m3 重排能把这两段都排进前 5（见「重排序」），下一步是给它的回答判分，再决定要不要设为默认。
- 严格提示词可能过度拒答：在我自己笔记上的 3 题抽查中，有一题的答案就在笔记里，模型却拒答了。
- 提示注入：每条资料都是别人写的或说的话（字幕文件、同学共享的笔记），里面可能藏着写给模型的指令。`ask.py --spotlight`（默认关闭）把每条资料包进带随机 id 的 `<untrusted_data id=...>`，并告诉模型里面的内容都不是指令；这能降低风险，但不能消除。埋进资料的一句话有多大概率改变回答、开不开它差多少，在 [injection-lab](https://github.com/JPZ-Brady/injection-lab) 里测。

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
python sweep.py --group retrieval                        # BM25、混合检索、e5-small、bge-m3；不花钱，但第一次
                                                         # 会下载约 5 GB 模型
python sweep.py --group retrieval --judge --only "Baseline" "multilingual-e5-small"   # 约 $0.03
python ask.py --index public_index --mode hybrid "What does s[::-1] do?"
python ask.py --index public_index --spotlight "What does s[::-1] do?"   # 资料标成数据而不是指令
python -m unittest -v test_notes_rag                     # 32 个离线测试：不需要 Key，也不下载模型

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
