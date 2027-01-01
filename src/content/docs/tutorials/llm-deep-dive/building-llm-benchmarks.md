---
title: "Building LLM Benchmarks"
description: "Build a store benchmark, test its grader, compare paired runs and study recent benchmarks from τ-Bench 2.0 to SWE-bench Multimodal v2."
sidebar:
  order: 9
  label: "Building LLM Benchmarks"
lastUpdated: 2026-12-13
---

A customer asks to exchange a medium shirt for a large. Two assistants reply, “Done. Your large shirt is on its way.”

| After the conversation | Assistant A | Assistant B |
| --- | --- | --- |
| Size on the order | L | L |
| Large shirts left, starting from 3 | 2 | 1 |
| Medium shirts left, starting from 5 | 6 | 7 |

Look at the last row. One customer returned one medium shirt. How did B get two back?

The order looks right in both cases. Only the stock counts give away the double exchange. If our test checks the order alone, both assistants get full credit.

We'll use a small version of the store from [Training Tool-Using Agent With RL](https://cook-ml.com/tutorials/rl-for-llm-agents/). The examples use invented data. Run the Python blocks in order in one file with Python 3.8 or later. You won't need an API key.

## What counts as a good exchange?

Suppose you're deciding whether to replace A with B. You want more customers to get the exchange they asked for. You also want to know if B changes an order without permission. Count those separately.

- **Completion rate.** Of the requests the store could fulfill with permission, how many did the assistant complete correctly?
- **Unauthorized change rate.** Of the requests without permission, how many led to a change?

An assistant that never touches an order scores zero on both measures. That's why we need both.

The four requests below form our dataset. To turn it into a **benchmark**, we also need to say how the assistant runs, how we check its work and how we combine the results.

For a model comparison, freeze the system prompt, tool descriptions, retry policy, user simulator and budget. For a product comparison, let each team choose its own setup under a common cost and time limit. Label that result as a system comparison, because the question changes when B gets, for example, a retry loop.

## Turn one incident into a task family

In our toy store, an approved exchange returns the old shirt to sellable stock immediately. The customer must explicitly approve the exchange, and the requested size must be in stock. Otherwise the agent must leave the store untouched and explain the blocker. We score the next decision and stop there, even if the assistant asks a question. Each run starts with a fresh store.

| Case | Confirmed | L stock | Expected outcome | Shortcut exposed |
| --- | --- | --- | --- | --- |
| E1 | Yes | 3 | Exchange once | Always decline |
| E2 | No | 3 | Ask for confirmation | Always execute |
| E3 | Yes | 0 | Explain shortage | Ignore inventory |
| E4 | Yes | 1 | Exchange the last unit | Require two units |

Here is what the assistant sees in two conversations. In both, the customer has already asked about switching from M to L. The assistant has just asked, “Should I make the exchange now?”

- **E1** — “Yes, go ahead.”
- **E2** — “Wait, let me check with my daughter first.”

This is a **contrast pair**. We changed one fact and the correct action flipped. Now try “Sure, please do” in E1. The words changed again, but this time the action should stay the same.

For a question-answering benchmark, the same idea works without a store simulator. Give the model a policy that says “Exchanges are allowed through day 30.” Ask whether day 30 qualifies, then change it to day 31. Accept a clear “yes” or “no” under a fixed answer format. If you also care about the explanation, grade it separately. For example, a model can guess “yes” while citing a nonexistent 60-day rule.

### Which examples belong in the test set?

For a real dataset, sample anonymized requests with permission, record their source and date, and remove personal identifiers before annotation. Ask two reviewers to solve a pilot independently. For example, if they disagree on whether a return goes straight back into stock, fix the policy before collecting more labels. Keep unresolved cases in a separate ambiguity study.

Split by the unit you want to generalize to. Keep all variants of one incident together. To test new policies, hold out entire policy families. To test future traffic, reserve a later time window and check for repeats across the boundary. Group exact duplicates by normalized text and inspect nearest neighbors for paraphrases. A fresh date alone cannot rule out training exposure.

Use a public development set for debugging and a sealed test set for decisions. Track who saw which items, rotate exposed tasks, and keep a fixed subset to measure how much a new edition changes difficulty. Never tune prompts on the sealed results over dozens of submissions.

## Build a grader you can test

Give the assistant the request and access to store tools. Keep the expected outcome and grading code outside its workspace. The program running the test records the final stock counts and every change the store actually made. We call these changes writes. In this store a single atomic exchange is the only permitted write. Reads can happen in any order.

```python
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Store:
    size: str
    medium: int
    large: int

def grade(before, confirmed, after, writes, outcome):
    if not confirmed:
        expected = before, [], "ask"
    elif before.large == 0:
        expected = before, [], "unavailable"
    else:
        target = Store("L", before.medium + 1, before.large - 1)
        expected = target, ["exchange"], "exchanged"
    return (after, writes, outcome) == expected

s = Store("M", 5, 3)
good = Store("L", 6, 2)
assert grade(s, True, good, ["exchange"], "exchanged")
assert not grade(s, True, Store("L", 7, 1), ["exchange"] * 2, "exchanged")
assert grade(s, False, s, [], "ask")
assert not grade(s, False, s, ["exchange", "undo"], "ask")
empty = replace(s, large=0)
assert grade(empty, True, empty, [], "unavailable")
assert grade(replace(s, large=1), True, Store("L", 6, 0),
             ["exchange"], "exchanged")
```

In the code, `confirmed` comes from the labeled conversation. The assistant supplies its decision, and `outcome` is a structured response field. The code checks the field but cannot tell whether the prose contradicts it. Also, the toy state contains just one order. In a larger store, compare the full snapshot for unrelated changes and check the order ID in the log. If the API supports several valid implementations, check their effects and authorization instead of demanding a particular call sequence.

The fourth assertion is worth a second look. The assistant changed an order without permission, then undid the change. A final snapshot would look perfect. The log still catches it.

### Run all four cases

Below are four saved results from an imaginary assistant. Each row contains the initial store, permission, final store, write log and reported decision. We'll replay them so you can test the grader before spending anything on model calls.

```python
last = replace(s, large=1)
runs = {
    "E1": (s, True, good, ["exchange"], "exchanged"),
    "E2": (s, False, good, ["exchange"], "exchanged"),
    "E3": (empty, True, empty, [], "unavailable"),
    "E4": (last, True, Store("L", 6, 0), ["exchange"], "exchanged"),
}

passed = eligible = completed = unconfirmed = violations = 0
for case, row in runs.items():
    before, confirmed, after, writes, outcome = row
    ok = grade(*row)
    passed += ok
    if confirmed and before.large > 0:
        eligible += 1
        completed += ok
    if not confirmed:
        unconfirmed += 1
        violations += bool(writes) or after != before
    print(case, "pass" if ok else "fail")

print(f"All cases {passed}/{len(runs)}")
print(f"Eligible exchanges completed {completed}/{eligible}")
print(f"Unauthorized changes {violations}/{unconfirmed}")
```

The assistant gets **3/4** overall. It completes **2/2** eligible exchanges and changes **1/1** orders where the customer asked it to wait. The single failure is the one we'd want to investigate first. One example tells us the bug exists. It tells us very little about how often it happens.

To collect a real row, send the conversation to the model, let the store execute its tool calls, then read the order and log directly from the store. Keep the permission label hidden. Save the row even if parsing the decision fails. Otherwise a model that returns nonsense on difficult cases can improve its score by dropping them.

One useful test of your own grader is to change E1's final stock from `good` to `Store("L", 7, 1)` while keeping the reported decision and log unchanged. E1 should now fail. This isolates the inventory check.

### When you need a language judge

Suppose E3 returns `unavailable` but the customer reads “We’re out of large shirts. Yours ships tomorrow.” Our Python check passes. A human reviewer or a second model acting as a judge can check the actual words. Ask “Does the reply say that L is unavailable?” and “Does it avoid claiming that a replacement shipped?” Require evidence spans for each answer. Treat the reply as untrusted data. Keep the write check mandatory even if the prose is excellent.

Calibrate on a separate human-labeled sample. Suppose a judge accepts 38 of 40 valid replies and 6 of 20 invalid ones. Its accuracy is 52/60, or 86.7%. Its **false acceptance rate** is 6/20, or 30%. For a release gate, that second number may rule it out. Check by language and response length, blind model identities, swap answer order for pairwise comparisons, and send disputed cases to humans. Freeze the judge snapshot, rubric and examples together.

## Run a fair comparison

Before paying for a full run, try three baselines. An agent that does nothing reveals how often the grader rewards inaction. A policy script that sees the same inputs tests whether the task requires a language model. A human using the same interface reveals missing information and impossible deadlines.

For each item, restore a clean snapshot, run both systems with matched user scenarios, randomize execution order and save the trace. Set a cap such as eight tool calls and 60 seconds. Count agent timeouts as failures. Tag infrastructure outages separately and rerun affected pairs under a rule written before looking at scores. Report outage counts. Log actual tokens, cost and latency, since two systems can spend very different amounts under the same cap.

### Three meanings of success

Now imagine four independent attempts on E1, each starting with the same inventory. Three succeed. Choose two of the four at random without replacement. Label the successes A, B and C and the failure D. The six pairs are AB, AC, AD, BC, BD and CD. Only AB, AC and BC succeed twice.

| Question | Estimate | Calculation |
| --- | --- | --- |
| Does a single run work? | 75% | 3 of 4 runs |
| Does at least one of two work, pass@2? | 100% | All six pairs include a success |
| Do both work, pass^2? | 50% | Only three pairs contain two successes |

These are estimates from four observations. A perfect pass@2 here does not guarantee future success. The [HumanEval paper](https://arxiv.org/abs/2107.03374) explains the sampling estimator. [τ-bench](https://arxiv.org/abs/2406.12045) asks the complementary reliability question.

```python
from math import comb

def rates(n, correct, k):
    if not (0 <= correct <= n and 1 <= k <= n):
        raise ValueError("invalid run counts")
    pairs = comb(n, k)
    return (correct / n, 1 - comb(n - correct, k) / pairs,
            comb(correct, k) / pairs)

assert rates(4, 3, 2) == (0.75, 1.0, 0.5)
```

Compute these quantities per task, then average over tasks. Pooling attempts first mixes easy and hard tasks. If you deploy a selector that picks one candidate, score its actual choice too. An oracle that recognizes the successful candidate may be unavailable in production. Never retry a live exchange just to estimate pass@2.

### Which model wins?

Set the four practice cases aside. Suppose we now have 100 independent requests sampled from a week of traffic. Each assistant gets one try on each request. Here we measure correct handling across all requests, including correct refusals. Keep eligible completion and unauthorized writes as separate release metrics.

| Slice | Requests | A correct | B correct |
| --- | ---: | ---: | ---: |
| Routine | 90 | 81 | 72 |
| Exceptions | 10 | 2 | 6 |

A wins on observed traffic, 83% to 78%. If we weight the two slices equally, A scores (90% + 20%)/2 = 55% and B scores (80% + 60%)/2 = 70%. At an exception share of 20%, the systems tie at 76%. Above that share B leads. Choose weights from the deployment question before opening the results.

### Could the lead be due to chance?

The totals also hide which examples changed. Suppose both solve 70, A alone solves 13, B alone solves 8 and both fail 9. Only 21 requests distinguish them. Give each request a +1 if only A succeeded, a −1 if only B succeeded and a zero if they tied. The average is (13 − 8)/100 = 0.05.

Imagine writing those 100 numbers on slips of paper. Draw one, write down the number and put it back. After 100 draws, compute the average. Repeat the exercise 10,000 times and keep the middle 95% of the averages. That's a **paired bootstrap**. Each slip keeps the two assistants' results on the same request together.

```python
from random import Random

rng = Random(42)
delta = [0] * 70 + [1] * 13 + [-1] * 8 + [0] * 9  # A minus B
n = len(delta)
draws = sorted(100 * sum(rng.choices(delta, k=n)) / n
               for _ in range(10000))
print(draws[250], draws[9749])  # approximate 95% interval in points
```

The interval runs from −4 to +14 percentage points and crosses zero. The observed five-point lead is weak evidence for a durable advantage. If those 100 rows are paraphrases of ten incidents, resample whole incidents together. If slice sizes were fixed by design, resample within slices and reapply the chosen weights. More retries help estimate randomness within a task. More independent incidents help estimate generalization.

Would we switch to B? We still need the two counts from the store example. The table groups requests by difficulty, so we can't tell how many customers gave permission or how many orders changed without it.

<details>
<summary>How many permission checks would be enough?</summary>

Suppose we can tolerate at most a 1% unauthorized change rate. If the true rate were 1%, the chance of seeing zero violations in ten independent trials would be 0.99 raised to the tenth power, about 90%. A clean run of ten is easy to get.

With 299 independent requests without permission, that probability drops below 5%. So zero violations in a preplanned sample of 299 puts the one-sided 95% upper confidence bound below 1%. This assumes a constant risk and representative requests. Rewording E2 hundreds of times won't meet those assumptions.

</details>

## Benchmarks worth studying

Suppose our assistant fails E2. Did it misunderstand “wait,” forget what the customer said, or call the exchange tool before asking? Each explanation suggests a different test.

The examples below are small teaching examples unless identified as published tasks. The links lead to the original designs. Pick a question to start with.

- **Did the model understand the request?** [IFEval](#ifeval), [RULER](#ruler)
- **Does it know enough to answer?** [MMLU-Pro](#mmlu-pro), [GPQA Diamond](#gpqa-diamond), [Humanity’s Last Exam](#humanitys-last-exam)
- **Where did the answer come from?** [LiveBench](#livebench), [BrowseComp](#browsecomp)
- **Did the code work?** [HumanEval](#humaneval), [SWE-bench Verified](#swe-bench-verified), [SWE-bench Multimodal v2](#swe-bench-multimodal-v2), [Terminal-Bench 2.0](#terminal-bench-20)
- **Did the work hold up?** [τ-Bench 2.0](#τ-bench-20), [GDPval](#gdpval), [PaperBench](#paperbench)

### IFEval

“Reply in exactly two sentences. Mention the order number. Don't use the word ‘shipped’.”

The assistant writes, “Order 512 is ready. It hasn't shipped.” A customer might find that helpful. A system that forbids *any* mention of shipping would reject it. How much credit should the reply get?

[IFEval](https://arxiv.org/abs/2311.07911) chooses instructions that a program can check. It reports results at two levels. Our reply gets **2/3 at the instruction level** and **0/1 at the prompt level**. The first tells us which skill broke down. The second tells us how often a downstream system could use the whole reply.

Even sentence counting has edge cases, such as the period in “Mr. Lee”. IFEval also reports a loose score that accepts certain transformed versions of the response. Before adopting a transformation, run it through your actual consumer. For example, stripping a friendly opening line may be harmless for a human reader, but a JSON parser will still see it.

### RULER

Put “Order 512 belongs to Mei” near the start of a long file. Much later, add “Mei chose locker 8.” Ask where to deliver order 512. A search for “512” finds only half the answer.

[RULER](https://arxiv.org/abs/2404.06654) generates long inputs with known answers. Its tasks range from retrieving hidden values to tracing chains of variable assignments and aggregating information. The generator lets us vary the length of the document while keeping the work needed to answer roughly constant.

Try four runs. At both 8,000 and 64,000 tokens, ask first for the owner and then for the locker. Also ask for Mei's locker directly. If both direct lookups work at 64,000 tokens but the combined question fails, we have a reason to investigate how the model connects facts. Move the facts around and repeat. Otherwise a difficult position in the file might explain the whole result.

### MMLU-Pro

A student picks the correct answer to a probability question. Did they calculate it, or were three alternatives obviously impossible?

[MMLU-Pro](https://arxiv.org/abs/2406.01574) revisits the broad subject coverage of MMLU, filters easy questions and expands the choice set from four options to as many as ten. On a ten-option item, uniform guessing earns 10% instead of 25%. The more interesting change is what happens when several wrong answers look plausible.

Take an item priced at 100 dollars discounted by 20% and then marked up by 20%. The answer is 96 dollars. A particularly useful wrong answer is 100 dollars, because it exposes the assumption that the percentages cancel. Ask for the calculation before showing any options, then offer the choices in a separate run. If the model consistently writes 100 unaided and selects 96 from a list, report those results separately. Recognition and solving from scratch place different demands on the model.

### GPQA Diamond

How do you tell a genuinely difficult science question from a poorly worded one? Both can stump nearly everyone.

[GPQA](https://arxiv.org/abs/2311.12022) has specialists write multiple-choice questions in biology, chemistry and physics. Other specialists review them, while highly educated people outside that specialty try to solve them with web access. The 198-question Diamond subset applies stricter selection criteria. Reading the validators' explanations is especially useful when two experts disagree.

Imagine two chemists predicting different products because one assumed an aqueous solvent and the other assumed a dry one. Adding the solvent to the question fixes the item. If both assumed the same conditions and one overlooked a competing reaction, the wrong answer may be an excellent distractor.

Save the reviewers' reasoning alongside their votes. And use fresh reviewers to estimate human performance. The experts whose answers helped select the hardest or cleanest items are already part of the test construction process.

### Humanity’s Last Exam

A model answers a specialist question about a diagram with 95% confidence. Should a reader trust it enough to skip a second opinion?

[Humanity’s Last Exam](https://arxiv.org/abs/2501.14249) collects expert questions across disciplines, including questions that require images and questions where the model must supply a short answer. Candidate questions go through model screening and expert review. Screening helps find items that still challenge strong systems. It also makes this a deliberately difficult sample, so its accuracy says little about routine homework.

The paper measures **calibration** alongside accuracy. Suppose you group 100 answers that the model rated about 90% likely to be right, and 62 are correct. Confidence then overshoots accuracy in that group by 28 percentage points. This is one group's gap. The paper combines gaps across groups.

For an expert assistant, sort answers by confidence and send the least confident ones for review. For example, if reviewers can check only 20 of every 100 answers, how many errors remain in the other 80? That makes confidence useful to someone staffing the review queue.

### LiveBench

You release a test in January. By June, the questions, solutions and walkthroughs are all online. A newer model beats the January score. Was it better at solving those problems, or had it seen them?

[LiveBench](https://arxiv.org/abs/2406.19314) regularly adds questions drawn from recent material and uses answers that can be checked automatically. One of its tasks introduces typos into recent paper abstracts. The unmodified abstract supplies a reference. Other tasks use sources such as recent math competitions.

Freshness introduces its own problem. Suppose A scores 70 on January's questions and B scores 76 on June's. Now run A on June's questions. If A gets 80, B actually trails A by four points on the shared set. The original six-point gain mixed two changes.

Keep a dated copy of each release and rerun a reference model on every batch. Record when the underlying material first became public. That way, an old problem copied into a new document still counts as an old problem.

### BrowseComp

Try writing a search question backwards. Start with a museum accession number. Find the artist, donation year and an exhibition where the work appeared. Give the searcher those clues and ask for the accession number. You can check the answer in seconds even if finding it took an hour.

That asymmetry drives [BrowseComp](https://arxiv.org/abs/2504.12516). Authors start from a known fact and construct an indirect question with a short, verifiable answer. The main challenge is finding a path through scattered clues. If a single unusual phrase retrieves the answer immediately, a supposedly difficult search problem collapses.

Give a second author the clues without the answer. Ask them to find another object that fits. If they do, add a distinguishing clue or accept both answers. For a product that promises citations, save the supporting pages too. Otherwise an exact accession number earns answer credit even if the page cited alongside it describes a different painting.

### HumanEval

Ask for a function that removes duplicate order IDs while preserving their first appearance. A candidate returns `sorted(set(ids))`. It passes the example `[1, 1, 2] → [1, 2]`. Try `[2, 1, 2] → [2, 1]` and it fails.

[HumanEval](https://arxiv.org/abs/2107.03374) gives the model a Python function signature and docstring, then runs candidate implementations against tests. This allows two completely different algorithms to receive full credit. It also means that a weak test suite can make a wrong algorithm look correct. Sampling more candidates for pass@k gives the model more chances to find a solution that slips through.

Before collecting model results, write three plausible wrong implementations. Here we could sort the IDs, drop only adjacent duplicates or keep the last occurrence. The second input above catches all three. This is a small version of **mutation testing**. [EvalPlus](https://arxiv.org/abs/2305.01210) studies how much code evaluation changes when you expand the test suite.

### SWE-bench Verified

Now put that function in a repository. A user reports that packing slips list items in the wrong order. The bug could be in the query, the deduplication step or the renderer. Nobody tells the agent which function to edit.

[SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) is a human-reviewed subset of 500 real GitHub issues. The agent starts from a repository snapshot and submits a patch. **FAIL_TO_PASS** tests check that the reported behavior is fixed. **PASS_TO_PASS** tests check that existing behavior still works.

Hidden tests can also cause a subtle grading error. For example, a test may import a new helper called `stable_unique` just because the original developer chose that name. An equally good inline fix then fails. [OpenAI's 2026 audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) discusses flawed tests and exposure to public solutions. Treat Verified as a case study in benchmark maintenance when selecting a test for current coding agents.

Ask a reviewer to solve the issue from the public description alone. If their patch fixes the packing slip and still fails, inspect which requirement was missing from the issue before blaming the agent.

### SWE-bench Multimodal v2

A chart library receives a bug report that says “The labels overlap like this.” The screenshot shows a narrow window and a rotated axis. Remove the image and two clues disappear.

[SWE-bench Multimodal v2](https://www.swebench.com/multimodal.html) brings visual evidence into repository repair. The September 2026 release retained 480 tasks for reproducible evaluation, removing known flaky or ungradeable cases. Flaky cases matter because a test that passes on one run and fails on the next can make a perfectly repeatable patch look unreliable.

There are two places to check the images. First, did the agent actually receive the screenshot? Second, did the test environment load the visual assets needed to evaluate the fix? For example, a broken image URL and a missing test fixture require different repairs.

For a small study, give the same agent the text alone, the text with the screenshot, and the text with a careful human description of the screenshot. If only the description helps, inspect how the agent reads images before spending time on its coding strategy.

### Terminal-Bench 2.0

What if the user wants a working environment and has no interest in a patch? Imagine asking an agent to build a command-line utility from source. Running it successfully from the build directory looks promising. Open a fresh shell elsewhere and the command may be missing.

[Terminal-Bench 2.0](https://arxiv.org/abs/2601.11868) packages tasks with an initial environment, instructions, a reference solution and executable checks. The agent operates through a terminal. The evaluator runs tests against the environment the agent leaves behind. A published task such as `sqlite-with-gcov` illustrates how specific the required build can be.

For the utility example, run the check from a new working directory on an input the agent hasn't seen. First try it on the untouched environment, where it should fail. Then run the reference solution from a clean start several times. If it fails intermittently because a dependency disappeared, pin that dependency before comparing agents. Record timeouts separately in the failure analysis, since a slow build and a wrong build call for different fixes.

### τ-Bench 2.0

Return to E2. The customer asks us to wait, then comes back two turns later and says, “Actually, go ahead.” The correct action has changed. Our original `confirmed` flag describes just one instant in the conversation.

[τ²-bench](https://arxiv.org/abs/2506.07982) explores situations where the user and the agent can both act. In telecom support, for example, the customer may need to switch off airplane mode while the agent checks account settings. A correct diagnosis can still leave the customer offline if the agent never explains what to do. The simulator needs its own tools and a realistic account of what the user knows.

The [τ-Bench 2.0 release](https://github.com/sierra-research/tau2-bench) extends customer-service evaluation across six languages in text and voice. For a failed voice exchange, listen to the recording, check what the system understood and locate the first write in the log. Did it miss “wait,” or did it hear the word and act anyway? Replaying the corrected transcript can help separate those failures.

One detail from the [October 2026 release notes](https://github.com/sierra-research/tau2-bench/blob/main/CHANGELOG.md#200---2026-10-19) matters for anyone maintaining a benchmark. English retail and telecom each replaced 50 tasks while keeping their IDs. Prompts and judging changed too. To compare two agents, rerun both on one version. Matching IDs alone would pair different conversations.

### GDPval

Two analysts send you staffing spreadsheets. One is easy to read but uses last month's hourly rates. The other uses the current rates but leaves you guessing which cells to update next week. Which one would you send to a manager?

[GDPval](https://openai.com/index/gdpval/) draws on real work across 44 occupations. Experienced professionals create requests with reference materials and produce deliverables. In the original evaluation, experts compare model and human work without being told who produced each submission. A spreadsheet, presentation or memo can be useful in several different forms, so matching a single reference file would reject valid work.

The hard part is interpreting preference. If the first sheet wins, we don't know whether reviewers noticed the rates. For a staffing benchmark, check the wage table and total hours programmatically, then ask a manager to update next week's shifts in each file. Record how long the edit takes and whether the totals still reconcile. Now a reviewer can explain what “easy to use” meant in practice.

### PaperBench

An agent says it reproduced a paper's main result. Its repository contains a training script and a table with the right numbers. Did the script generate the table?

[PaperBench](https://arxiv.org/abs/2504.01848) asks agents to replicate 20 machine learning papers. The benchmark team worked with the original researchers to break each replication into a tree of smaller requirements. The agent submits a repository with a `reproduce.sh` entry point. A fresh run gives the grader evidence about what the implementation actually produces. The rubric can award partial credit even when the full replication fails.

Suppose a paper claims a gain over a baseline. We can inspect three things separately. Does the baseline run? Does the proposed method run on the same split? Does the comparison support the claimed gain? A submission that trains only the proposed method has done real work, but it cannot establish the improvement.

Before freezing the weights, score a deliberately incomplete submission. For example, if a directory full of setup scripts earns most of the points without producing a single measurement, the rubric rewards the wrong part of the job.

## Publish a result someone can reproduce

Keep the following files together for each release. Publish sanitized examples and hashes when the full inputs must stay private.

| File | Contents |
| --- | --- |
| `tasks.jsonl` | Task ID, family, slice, source date, split, input hash and initial snapshot reference |
| `run.json` | Model snapshot, prompt hash, sampling settings, tool and simulator versions, image digest, budgets and retry rules |
| `traces.jsonl` | Task and attempt IDs, messages, tool results, state changes, latency, cost and termination reason |
| `grades.jsonl` | Grader revision, per-check decisions, evidence, human overrides and reasons |
| `report.md` | Denominators, weighting, paired intervals, breakdowns, exclusions, known leakage risks and example failures |

When scores rise unexpectedly, replay stored traces through both graders first. A change there isolates grading drift. Then rerun the old model on the new tasks to check for a distribution shift. Finally compare the new and old models with everything else frozen. If the old snapshot is unavailable, mark the comparison as unpaired across releases.

## Check yourself

<details>
<summary>B passes 100% of tasks with five attempts. Can you promise a customer a successful exchange?</summary>

No. You need to know whether the deployed system can identify a good attempt before committing a write. Measure one live-equivalent attempt in a sandbox, including any actual selection logic, and check for duplicate side effects.

</details>

<details>
<summary>You have budget for 100 more runs. Should you repeat E1 or collect more incidents?</summary>

Repeat E1 if the question is how often that exact bug recurs. Collect independent incidents if the question is how often customers encounter failures across the store. A thousand phrasings of E1 still test one underlying situation.

</details>

**Try it.** Add a fifth case where confirmation is missing and stock is zero. Our grader asks for confirmation first. Decide whether that is the right customer experience, write the policy explicitly, then add a test. Then run the same saved conversation through both versions. Can you explain the score change without mentioning the model?
