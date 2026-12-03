# RAG for Category Marketing: Competitor Intelligence from Earnings Calls

**Rival Radar** is a retrieval-augmented generation (RAG) assistant for category and brand marketing teams. A category marketer asks a question in plain English, such as *"How are rivals describing trade-down in 2024?"* About a minute later they get a brief built from competitors' earnings calls, with a source for every claim.

The repository also includes **Reading the Rivals**, a business case study on whether a brand team should build a tool like this, buy a research platform, or keep reading calls by hand.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afrinhaque19-beep/rag-for-category-marketing/blob/main/notebooks/Rival_Radar_Competitor_Intelligence_RAG.ipynb)
&nbsp;·&nbsp; [Read the case study (PDF)](case-study/Reading_the_Rivals_Case.pdf)

---

## Why I built this

I'm a software engineer with an MBA in marketing, and I started with one honest question: **can RAG make strategy and management workflows easier and more efficient?**

Much strategy work begins with reading: earnings calls, annual reports and market research, followed by the slow job of comparing them and turning them into a slide someone can act on. RAG is good at finding, comparing and citing, so I wanted to test it on a real workflow instead of a demo. I picked competitor analysis for a category marketing team because the sources are public and the questions are concrete.

What I've found so far:

- **It helps with the reading.** A question that would take an analyst hours across many transcripts gets a cited first draft in about a minute, comparing rivals or years side by side.
- **It only helps when it's checked.** The model made convincing mistakes, such as crediting a brand to the wrong company or answering a cereal question with toothpaste evidence. What made the output usable was code that checks quotes, figures and attribution, plus a person reviewing the sources.
- **It doesn't replace judgement.** It can tell you what a rival said. Deciding what to do about it is still a management call.
- **The hard part wasn't the code.** It was deciding which questions a brand team actually needs answered, and which ones the tool should refuse.

So my answer so far is: yes, for the reading, comparing and citing that slow strategy work down, as long as the tool is scoped carefully and its output is checked. This is a prototype on public research data, not a product. If you work in brand, category or strategy roles, I'd like to hear where a tool like this would help you, and where it would get in the way.

## Why category marketing needs this

Category plans depend on what rivals will do next: their prices, promotions, launches and how much they spend behind their brands. Listed competitors explain most of this every quarter on their earnings calls, which are public and free. The problem isn't getting hold of the information. It's finding the time to use it:

- **Speed:** four rivals × four calls a year × 50–100 pages each is more than one analyst can read and compare before the planning window closes.
- **Comparability:** the insight is in comparing rivals and years, which reading call by call rarely gets to.
- **Trust:** a brief that reaches leadership has to be checkable.

Rival Radar reads the calls, compares rivals fairly, and cites everything, so the analyst's job shifts from reading to checking and deciding.

![The 2023–2025 squeeze in US household and personal care](docs/images/category-squeeze.png)

## What a brief looks like

Each answer contains:

- a **headline** that answers the question in one sentence;
- **what they said**: two or three points per rival or per year, each ending with a source tag such as `[S4]`;
- **so what for the category**: implications labelled as interpretation, each naming a rival's move, a category and an action;
- **gaps**: what the calls do not show;
- a **sources table** listing each passage's company, call date, section and speaker.

![How Rival Radar works](docs/images/how-it-works.png)

### Example questions

- What did P&G say about tariffs and pricing on its latest call?
- How are rivals describing trade-down and private label in 2024?
- Compare how Church & Dwight and Clorox talk about advertising investment.
- How has Clorox's story changed from 2023 to 2025?
- What did analysts push Kimberly-Clark on in Q&A?

### What to ask it, and what not to

Rival Radar knows what rivals **said to investors**. It does not know what shoppers bought or thought, shelf prices, or anything after May 2025. If you ask it about those, it says "not covered" instead of guessing.

![Scope map](docs/images/scope-map.png)

## How it works

![Pipeline architecture](docs/images/architecture.png)

| Step | Technique | Why it matters for marketers |
| --- | --- | --- |
| Understand the question | Rule-based entity linking (brands → companies), routing (one rival, compare, trend) | "Huggies" means Kimberly-Clark; "latest call" means the right date |
| Speak the calls' language | Multi-Query rewriting | "Trade-down" becomes "private-label share" and "value-seeking consumer" |
| Set filters | Self-Query (Pydantic) plus Python validation | Dates, Q&A or prepared remarks, analysts or management, never invented |
| Index | Speaker-turn chunking, contextual headers, Q&A pairing | Every passage knows who said it, and when |
| Search fairly | Hybrid search (bge-small vectors + BM25, fused with RRF); balanced retrieval per rival or year | One talkative company can't crowd out the others |
| Write | Grounded generation with citations | Answers come only from retrieved passages |
| Check | Verification in code | Quotes must appear word for word, figures must match, and each claim must belong to the right company |

The design principle: **the model reads and writes; every decision that must not be wrong is a checked rule.**

## Run it

1. Open the notebook in Google Colab using the badge above, and choose a **T4 GPU** runtime.
2. Run **Part 0** (setup, about 5 minutes) and **Step 4** (indexing). The first run extracts the five companies' calls from the dataset and can save the extract to Google Drive, so later sessions start faster.
3. Ask questions in cell **C.2**.

| Component | Choice |
| --- | --- |
| LLM | Qwen3 8B via [Ollama](https://ollama.com) (temperature 0, 16k context); one setting switches to a cloud model |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Framework | LangChain (`init_chat_model`, structured output, `RunnableParallel`), `rank_bm25` |
| Tracing | LangSmith (optional, off by default) |
| Speed | About 30–60 seconds per question on a free T4 |
| Software cost | $0 |

## Data

The data is about 50 earnings calls (January 2023 to May 2025) from Colgate-Palmolive (CL), Procter & Gamble (PG), Kimberly-Clark (KMB), Church & Dwight (CHD) and Clorox (CLX). They come from the [S&P 500 Earnings Call Transcripts](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts) dataset on Hugging Face. The notebook downloads the dataset itself; no transcripts are stored in this repository.

> **Licence note:** the dataset is licensed for research and education only. This project is a portfolio and teaching prototype. Commercial use would need a licensed transcript feed.

## Evaluation

The notebook's **Part D** evaluates the system in three ways:

- **Routing and retrieval:** a golden set of questions is scored for routing, company coverage, filter compliance and term precision.
- **Ablation:** the same plans run with vector search, BM25, Multi-Query or balanced retrieval switched off, to show what each one adds.
- **Answer checks:** a verification report covers verified quotes, removed citations, uncited points, attribution flags and flagged figures.

During development, the notebook logic was also tested offline against synthetic transcripts and a deliberately misbehaving stand-in model (35 checks).

### Results (notebook run, December 2026; Qwen3 8B on a free Colab T4)

**Golden set (8 questions):** routing, company coverage and filter compliance were all **8/8 (100%)**, mean term precision was **0.79**, and the out-of-scope refusal check (Unilever) **passed**.

**Ablation:**

| Setting | companies_ok | filters_ok | term_precision |
| --- | --- | --- | --- |
| Full pipeline | 1.00 | 1.00 | 0.79 |
| Vector search only (no BM25) | 1.00 | 1.00 | 0.75 |
| BM25 only (no vectors) | 1.00 | 1.00 | 0.81 |
| No Multi-Query rewrites | 1.00 | 1.00 | 0.81 |
| No balanced retrieval | **0.88** | 1.00 | 0.79 |

**Full briefs (3 questions):** 22–36 seconds each. On the price-and-volume brief, the verifier confirmed 14 of 19 quotations and caught 5 that did not match the transcript word for word; it also flagged 2 unsourced points. No invalid citations or unsupported figures were found.

**What this shows, honestly:**

- **Balanced retrieval clearly matters:** without it, one rival disappeared from one comparison, the crowding-out problem it is designed to prevent.
- **Verification catches real errors** on real calls, not just on test data.
- **The other ablation differences are noise.** With 8 questions, 0.02 in term precision is one or two passages, and the metric favours exact keywords. Three of the four metrics hit 100% almost everywhere, so the golden set is too easy to separate the techniques. A larger, harder test set is the next step.
- **Code checks wording, not meaning.** In one brief, a concern raised by an *analyst* on a P&G call was later presented as the company's own view. That is why a person still reviews the cited passages.

## The case study

[**Reading the Rivals: Should Colgate-Palmolive Build an AI Assistant for Competitor Intelligence?**](case-study/Reading_the_Rivals_Case.pdf) is a decision-focused business case for MBA and executive courses in marketing strategy, competitive strategy and AI for managers. It has three parts:

- **The case:** a category marketing director must choose between scaling an in-house RAG pilot, buying a commercial platform, or returning to manual analysis.
- **Teaching note:** an 80-minute plan, weighted options, a cost and return model, SWOT, a build/buy/partner decision tree, and risks.
- **Technical appendix:** the design and evaluation of this prototype.

*The characters, meetings, internal data and pilot results in the case are fictional, and Colgate-Palmolive did not take part in it. Industry figures and company statements are real and come from public sources. The software and its failure modes are real.*

## Limitations

- Retrieval returns the top 10–12 passages, so "list every rival that…" questions can miss cases.
- Verification checks wording, not meaning. A human still reviews the cited passages.
- It covers five US-listed companies only, with data ending May 2025.
- A small local model writes fluently but needs the checks around it.

## Licence

The code is released under the [MIT License](LICENSE). The case study is © 2026 the repository owner and may be used for teaching with attribution.
