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

For a model comparison, freeze the system prompt, tool descriptions, retry policy, user simulator and budget. For a product comparison, let each team choose its own setup under a common cost and time limit. Label that result as a system comparison. Giving B a retry loop changes the question.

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

For a question-answering benchmark, the same idea works without a store simulator. Give the model a policy that says “Exchanges are allowed through day 30.” Ask whether day 30 qualifies, then change it to day 31. Accept a clear “yes” or “no” under a fixed answer format. If you also care about the explanation, grade it separately. A model can guess “yes” while citing a nonexistent 60-day rule.

### Which examples belong in the test set?

For a real dataset, sample anonymized requests with permission, record their source and date, and remove personal identifiers before annotation. Ask two reviewers to solve a pilot independently. If they disagree on whether a return goes straight back into stock, fix the policy before collecting more labels. Keep unresolved cases in a separate ambiguity study.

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

For the double exchange, I’d start with τ-Bench. It lets the customer and the assistant interact, so we can follow a request beyond the first decision. What happens if the customer changes their mind halfway through?

### Two 2026 updates worth reproducing

**[τ-Bench 2.0](https://github.com/sierra-research/tau2-bench), October 19.** The same service scenarios can now be studied across six languages in text and voice. Run a matched retail task in English text, Chinese text and Chinese voice. Inspect whether the agent misheard an entity, misunderstood a policy or made the wrong write. A single final score conflates all three. Review localization and simulator behavior before attributing the gap to the agent.

The [release notes](https://github.com/sierra-research/tau2-bench/blob/main/CHANGELOG.md#200---2026-10-19) document 50 replacements in each of English retail and telecom under existing IDs, as well as changed prompts and judging. An ID match does not guarantee a paired experiment. Hash the task contents and rerun both systems on the same edition. Rescoring old traces alone cannot repair changed inputs.

**[SWE-bench Multimodal v2](https://github.com/SWE-bench/SWE-bench), September 1.** The project announced local evaluation for [480 tasks](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multimodal). A software issue may contain visual evidence that disappears when you extract the text. Run the same agent with and without the images, holding the repository revision and test suite fixed. Review a sample where the image matters and a control sample where it is redundant. A gain on both could reflect changes in the prompt or agent setup. Passing tests only covers the behaviors those tests exercise.

### Pick a design to borrow

| If the risk is… | Study | What to borrow and where it stops |
| --- | --- | --- |
| Memorized academic questions | [LiveBench](https://github.com/LiveBench/LiveBench) | Refresh dated questions and use objective checks. Report the release since changing difficulty can move the score. |
| Shallow expert reasoning | [GPQA Diamond](https://arxiv.org/abs/2311.12022) and [Humanity’s Last Exam](https://github.com/centerforaisafety/hle) | Use expert review and hard questions. Compare multiple choice with free response to probe guessing. Neither samples everyday traffic. |
| Losing evidence in a long input | [RULER](https://arxiv.org/abs/2404.06654) | Sweep context length and task complexity separately. Synthetic retrieval does not establish that a model can reconcile conflicting documents. |
| Missing explicit constraints | [IFEval](https://arxiv.org/abs/2311.07911) | Check each verifiable instruction and the whole prompt. A correctly formatted answer can still be wrong. |
| Unsupported web answers | [BrowseComp](https://arxiv.org/abs/2504.12516) | Use hard-to-find facts with short checkable answers. Add citation verification if evidence quality matters. Record the search date and tool budget. |
| Code that passes weak tests | [SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) and [Terminal-Bench 2.0](https://github.com/harbor-framework/terminal-bench-2) | Pin the starting environment and run executable checks. Include regression tests and inspect failures caused by the environment. |
| Incomplete professional work | [GDPval](https://openai.com/index/gdpval/) | Compare realistic deliverables through expert review. Separate preference from hard requirements such as a reconciled total. |
| A convincing but irreproducible research report | [PaperBench](https://github.com/openai/frontier-evals/tree/main/project/paperbench) | Break replication into inspectable milestones. Check whether the submitted code runs before crediting a claimed result. |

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
