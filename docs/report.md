# How many trials before you can say version B departs from version A?

Technical report for firstfork 0.1.0, 2026-12-30. All tables and rates are filled in by
[`make_report.py`](../case_study/make_report.py) from the files in [`case_study/results`](../case_study/results). Plain counts of
live runs were read from the [saved traces](../case_study/live-heldout-traces.tar.gz).

The main results come from a real model, `google/gemma-4-e4b`, running a small agent with injected faults. A scripted
model with invented noise gives a larger second set. The two are never averaged.

## Short answer

- **With five trials per version**, firstfork named the exact step in <!--live-heldout:exact-all5-->31.5%<!--/--> of
  <!--live-heldout:all-pairs-->82<!--/--> live held-out pairs where the fault fired
  (95% interval <!--live-heldout:exact-all5-range-->23.8% to 39.8%<!--/-->), with
  <!--live-heldout:false_alarm_scenario5-->0.7%<!--/--> false alarms per scenario. For faults that change a recorded step,
  it was exact on <!--live-heldout:exact_step5-->40%<!--/--> of <!--live-heldout:pairs-->64<!--/--> pairs
  (95% interval <!--live-heldout:exact_step5-range-->31% to 49%<!--/-->). The step comparison ignores reply text by
  design, so reply-only faults count as misses.
- For **one scenario**, four trials per version is the least that can flag anything, and it is enough only if the
  change happens every time. A change that hits half of B's runs needs about <!--plan50-->12<!--/-->; one that hits 10% needs
  about <!--plan10-->78<!--/-->.
- For **a suite of 20 scenarios**, three trials per version were enough to notice that *something* changed, in at
  least 90% of draws, for every fault that altered a step. Locating it in a given scenario still took more.
- For faults that change a recorded step, firstfork was right <!--live-heldout:exact_when_detected5-->98.9%<!--/--> of
  the time when it named a step at five trials. Where the fault happened in at least 90% of runs, it found the exact
  step <!--live-heldout:steady5-->96%<!--/--> of the time.
- For that subset, **comparing one pair of runs names the right step more often** (<!--live-heldout:mismatch-exact-->61%<!--/-->), but "finds" a change between identical
  versions <!--live-heldout:mismatch-false-alarm-->31%<!--/--> of the time.
- **Steps do not always beat pass or fail.** Across the whole suite, pass or fail noticed every fault its check can
  see at two trials in most draws, earlier than the steps did. Steps add the location, and the faults that the check
  cannot see.

## Question

An agent gives different runs for the same request, so one run of each version cannot show whether a change made it
worse. We ask how many repeated trials are needed to say that B behaves differently or worse, and at which step it
first departs. The three sub-questions and all metrics were [written down](protocol.md) before the code.

## Method

1. **Align.** Each run becomes a list of steps: tool name, arguments, result, and the way each turn ends. All runs of a
   scenario, from both versions, are aligned to the run closest to all others (Needleman-Wunsch). The versions' labels
   are not used, so swapping labels cannot change the alignment.
2. **Measure.** For each step and field, the gap is the total variation distance between A's and B's values: 0 when both
   show the same mix, 1 when they share nothing.
3. **Test.** The version labels are shuffled, in every possible way for up to six trials per version and 4,999 random
   ways above that. Each field is scored against its own spread, so a field that varies within a version needs a larger
   gap. The Westfall-Young min-p method corrects for looking at many fields.
4. **Locate.** The first field, in step order, with corrected p of at most 0.05 is the reported fork.
5. **Suite.** Fisher's method combines the scenarios, again by shuffling labels inside each one.
6. **Outcome.** Pass rates are compared with a one-sided permutation test inside scenarios. "Not worse" needs Newcombe's
   90% interval to exclude a drop larger than the accepted margin. Everything else is "not enough evidence".

### Experiment

The agent is [`nutritrack-agent-lab`](https://github.com/hei1sme/nutritrack-agent-lab): four tools over 24 synthetic
recipes. It gets 30 conversations with pass or fail checks. Ten faults were injected, one at a time. Three faults and
ten conversations were for development; the other seven faults and 20 conversations were held out.

**Live runs.** `google/gemma-4-e4b` in LM Studio on a laptop GPU, temperature 0.7, a new seed for every run: 24 clean
runs and 12 per fault for each held-out scenario, 2,160 in all. The plan was committed before the first of them. The
clean agent passed 394 of 480 runs. It failed two scenarios every time, and the pass or fail check cannot see any fault
there. In 13 of 20 scenarios it did not always take the same path.

**Scripted runs.** The scripted model rewords a limit or reorders ingredients with probability 0.2 per item, and opens a
recipe nobody asked for with probability 0.1 after a search. Results for noise 0 and 0.4 are also below. There are 40
clean runs and 20 per fault for each scenario.

Each fault records the step where it first changed something, which gives the true answer without hand labels.

## Results with the live model

All faults and scenarios here were held out.

### One scenario at a time

<!--live-heldout:trials-->
| Trials per version | Exact step, all fired pairs | Detected | Exact step, faults that change a recorded step | Pass/fail alone | False alarm, scenario | False alarm, suite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 0% | 0.0% | 1.0% |
| 3 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 21% | 0.0% | 4.0% |
| 4 | 20.6% (14.0% to 27.7%) | 27% | 26% (18% to 35%) | 17% | 0.2% | 4.0% |
| 5 | 31.5% (23.8% to 39.8%) | 41% | 40% (31% to 49%) | 26% | 0.7% | 3.5% |
| 6 | 28.9% (20.8% to 37.5%) | 38% | 37% (28% to 46%) | 34% | 0.4% | 3.5% |
| 8 | 44.1% (35.1% to 53.1%) | 57% | 57% (47% to 66%) | 48% | 1.0% | 5.5% |
| 10 | 56.0% (46.6% to 65.5%) | 72% | 72% (62% to 80%) | 60% | 1.0% | 7.0% |
<!--/-->

Each pair uses 40 random draws. "Detected" and "Pass/fail alone" use the subset of
<!--live-heldout:pairs-->64<!--/--> pairs with faults that change a recorded step. False alarms use 200 draws of two
groups from the same clean agent. Ranges are 95% bootstrap intervals over pairs. "Pass/fail alone" is a one-sided Fisher
test, which can reach 0.05 with three trials, while the two-sided step test needs four.

Detection does not rise smoothly: six trials did no better than five. With few trials only a few p-values are
possible. If A never varies, a fault must appear in at least four of B's five runs, or five of six, to reach 0.05.

### How often the fault happens matters most

<!--live-heldout:firing-->
| Fault happened in | Pairs | 4 trials | 5 trials | 8 trials | 10 trials |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90% or more | 16 | 80% | 96% | 100% | 100% |
| 50% to 89% | 29 | 13% | 34% | 64% | 90% |
| under 50% | 19 | 2% | 4% | 8% | 20% |
<!--/-->

Share of draws with the exact step for faults that change a recorded step. Some faults act in only 50% to 70% of runs
by design. Others need a call that the model makes only sometimes.

The same relation, calculated for the best case where A never varies:

<!--planning-->
| B goes wrong in | Trials per version for an 80% chance |
| --- | ---: |
| 100% | 4 |
| 90% | 5 |
| 70% | 8 |
| 50% | 12 |
| 30% | 21 |
| 20% | 39 |
| 10% | 78 |
<!--/-->

`firstfork plan --rate 0.5` prints this for any rate.

### Per fault, at five trials

<!--live-heldout:faults5-->
| Fault | Scenarios | Detected | Exact step | Pass/fail alone | Suite test on steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loses an ingredient, 50% of runs | 16 | 15% | 15% | 11% | 100% |
| Skips a lookup, 70% of runs | 10 | 53% | 52% | 33% | 100% |
| Tool fails, 50% of runs | 20 | 15% | 15% | 10% | 100% |
| Plans the wrong day | 4 | 81% | 81% | 86% | 100% |
| Wrong figure in a result | 6 | 94% | 94% | 0% | 100% |
| Wrong figure in the reply | 18 | 0% | 0% | 42% | 0% |
| Calls the wrong tool | 8 | 81% | 81% | 73% | 100% |
<!--/-->

### The whole suite

<!--live-heldout:suite-->
| Fault | Steps, n=2 | Steps, n=3 | Steps, n=4 | Steps, n=5 | Pass/fail, n=2 | Pass/fail, n=3 | Pass/fail, n=4 | Pass/fail, n=5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Loses an ingredient, 50% of runs | 48% | 90% | 100% | 100% | 100% | 100% | 100% | 100% |
| Skips a lookup, 70% of runs | 55% | 100% | 100% | 100% | 95% | 100% | 100% | 100% |
| Tool fails, 50% of runs | 57% | 95% | 100% | 100% | 100% | 100% | 100% | 100% |
| Plans the wrong day | 32% | 98% | 100% | 100% | 82% | 100% | 100% | 100% |
| Wrong figure in a result | 90% | 100% | 100% | 100% | 0% | 2% | 0% | 0% |
| Wrong figure in the reply | 0% | 0% | 5% | 0% | 100% | 100% | 100% | 100% |
| Calls the wrong tool | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| *No fault (false alarms)* | 1.0% | 4.0% | 4.0% | 3.5% | 1.5% | 3.0% | 2.5% | 1.5% |
<!--/-->

The left half is the share of draws where the step test noticed a change. The right half is the share where pass or
fail gave the verdict "worse".

- **Wrong figure in a result** is the case for looking at steps: pass or fail almost never notices it, at any number of
  trials shown, and the step test finds it.
- **Wrong figure in the reply** is the opposite. No step changes, so the step test stays near its false alarm rate, as
  the protocol predicted. Only the check notices it.

### Against comparing one pair of runs

<!--live-heldout:baselines-->
| Method | Exact step, faults that change a recorded step | Exact step, faults in a model turn | False alarm |
| --- | ---: | ---: | ---: |
| firstfork, 5 runs per version | 40% | 45% | 0.7% |
| First mismatch, 1 run per version | 61% | 61% | 30.8% |
| Shadow 3.2.5 first divergence, 1 run per version | not scored | 58% | 30.8% |
<!--/-->

The baselines use one run per version and firstfork uses five, so this is not a contest at equal cost. A single pair
names the right step clearly more often, because it always answers when anything differs. The price is a "difference" in
<!--live-heldout:mismatch-false-alarm-->31%<!--/--> of comparisons between two runs of the *same* version. Use one pair to look for a cause when you
already know something broke; use repeated trials to decide whether something did.

Shadow's `first_divergence` compares two traces by design and is one part of a larger tool, so this
says nothing about the rest of it. It received the same steps without results, since it reads model turns. Its answer
counted as right if either side's turn matched.

## Results with the scripted model

At noise 0.2 and five trials per version, firstfork named the exact step in
<!--scripted-heldout-noise0.2:exact-all5-->31.6%<!--/--> of <!--scripted-heldout-noise0.2:all-pairs-->97<!--/--> fired pairs
(95% interval <!--scripted-heldout-noise0.2:exact-all5-range-->24.7% to 39.2%<!--/-->), with
<!--scripted-heldout-noise0.2:false_alarm_scenario5-->1.1%<!--/--> false alarms per scenario. For faults that change a
recorded step, it was exact on <!--scripted-heldout-noise0.2:exact_step5-->37%<!--/--> of
<!--scripted-heldout-noise0.2:pairs-->82<!--/--> pairs (95% interval <!--scripted-heldout-noise0.2:exact_step5-range-->29% to 46%<!--/-->).

### One scenario at a time

<!--scripted-heldout-noise0.2:trials-->
| Trials per version | Exact step, all fired pairs | Detected | Exact step, faults that change a recorded step | Pass/fail alone | False alarm, scenario | False alarm, suite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 0% | 0.0% | 3.5% |
| 3 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 21% | 0.0% | 3.5% |
| 4 | 20.8% (15.1% to 27.2%) | 25% | 25% (18% to 32%) | 19% | 0.4% | 5.5% |
| 5 | 31.6% (24.7% to 39.2%) | 38% | 37% (29% to 46%) | 26% | 1.1% | 4.0% |
| 6 | 29.8% (22.8% to 37.5%) | 36% | 35% (27% to 44%) | 32% | 0.3% | 4.0% |
| 8 | 43.9% (36.2% to 51.8%) | 53% | 52% (44% to 60%) | 41% | 1.2% | 5.5% |
| 10 | 53.0% (44.6% to 61.3%) | 64% | 63% (54% to 71%) | 47% | 1.5% | 4.5% |
<!--/-->

The columns use the same definitions and draws as in the live table.

### How often the fault happens matters most

<!--scripted-heldout-noise0.2:firing-->
| Fault happened in | Pairs | 4 trials | 5 trials | 8 trials | 10 trials |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90% or more | 18 | 81% | 98% | 99% | 99% |
| 50% to 89% | 35 | 15% | 34% | 64% | 84% |
| under 50% | 29 | 2% | 4% | 8% | 15% |
<!--/-->

This table covers faults that change a recorded step. Some faults can act only when the scripted model makes an
unrequested call, which is rare.

### Per fault, at five trials

<!--scripted-heldout-noise0.2:faults5-->
| Fault | Scenarios | Detected | Exact step | Pass/fail alone | Suite test on steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loses an ingredient, 50% of runs | 16 | 27% | 26% | 14% | 100% |
| Skips a lookup, 70% of runs | 18 | 28% | 28% | 29% | 100% |
| Tool fails, 50% of runs | 20 | 19% | 19% | 8% | 100% |
| Plans the wrong day | 4 | 100% | 99% | 100% | 100% |
| Wrong figure in a result | 16 | 40% | 37% | 0% | 100% |
| Wrong figure in the reply | 15 | 2% | 0% | 53% | 10% |
| Calls the wrong tool | 8 | 98% | 97% | 100% | 100% |
<!--/-->

### The whole suite

<!--scripted-heldout-noise0.2:suite-->
| Fault | Steps, n=2 | Steps, n=3 | Steps, n=4 | Steps, n=5 | Pass/fail, n=2 | Pass/fail, n=3 | Pass/fail, n=4 | Pass/fail, n=5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Loses an ingredient, 50% of runs | 52% | 90% | 100% | 100% | 100% | 100% | 100% | 100% |
| Skips a lookup, 70% of runs | 48% | 98% | 100% | 100% | 100% | 100% | 100% | 100% |
| Tool fails, 50% of runs | 65% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Plans the wrong day | 32% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Wrong figure in a result | 80% | 100% | 100% | 100% | 0% | 0% | 0% | 0% |
| Wrong figure in the reply | 0% | 2% | 0% | 10% | 100% | 100% | 100% | 100% |
| Calls the wrong tool | 85% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| *No fault (false alarms)* | 3.5% | 3.5% | 5.5% | 4.0% | 0.0% | 0.0% | 0.0% | 0.0% |
<!--/-->

### Against comparing one pair of runs

<!--scripted-heldout-noise0.2:baselines-->
| Method | Exact step, faults that change a recorded step | Exact step, faults in a model turn | False alarm |
| --- | ---: | ---: | ---: |
| firstfork, 5 runs per version | 37% | 45% | 1.1% |
| First mismatch, 1 run per version | 49% | 48% | 51.0% |
| Shadow 3.2.5 first divergence, 1 run per version | not scored | 48% | 51.0% |
<!--/-->

### Other noise levels

No noise:

<!--scripted-heldout-noise0:trials-->
| Trials per version | Exact step, all fired pairs | Detected | Exact step, faults that change a recorded step | Pass/fail alone | False alarm, scenario | False alarm, suite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 0% | 0.0% | 0.0% |
| 3 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 27% | 0.0% | 0.0% |
| 4 | 29.6% (21.0% to 39.2%) | 37% | 37% (27% to 47%) | 24% | 0.0% | 0.0% |
| 5 | 40.9% (32.2% to 50.0%) | 50% | 50% (41% to 59%) | 33% | 0.0% | 0.0% |
| 6 | 35.0% (26.3% to 44.5%) | 43% | 43% (34% to 53%) | 41% | 0.0% | 0.0% |
| 8 | 53.9% (45.3% to 62.6%) | 67% | 67% (59% to 74%) | 53% | 0.0% | 0.0% |
| 10 | 67.0% (58.1% to 75.5%) | 83% | 83% (77% to 88%) | 60% | 0.0% | 0.0% |
<!--/-->

<!--scripted-heldout-noise0:baselines-->
| Method | Exact step, faults that change a recorded step | Exact step, faults in a model turn | False alarm |
| --- | ---: | ---: | ---: |
| firstfork, 5 runs per version | 50% | 57% | 0.0% |
| First mismatch, 1 run per version | 69% | 72% | 0.0% |
| Shadow 3.2.5 first divergence, 1 run per version | not scored | 72% | 0.0% |
<!--/-->

Noise 0.4:

<!--scripted-heldout-noise0.4:trials-->
| Trials per version | Exact step, all fired pairs | Detected | Exact step, faults that change a recorded step | Pass/fail alone | False alarm, scenario | False alarm, suite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 0% | 0.0% | 3.0% |
| 3 | 0.0% (0.0% to 0.0%) | 0% | 0% (0% to 0%) | 21% | 0.0% | 4.0% |
| 4 | 14.4% (10.3% to 18.6%) | 18% | 17% (12% to 22%) | 19% | 1.0% | 6.5% |
| 5 | 25.4% (18.6% to 32.4%) | 31% | 30% (22% to 38%) | 25% | 1.8% | 5.0% |
| 6 | 27.3% (20.3% to 34.4%) | 34% | 32% (24% to 41%) | 31% | 1.1% | 4.5% |
| 8 | 41.8% (34.3% to 49.6%) | 51% | 49% (41% to 57%) | 40% | 2.5% | 6.5% |
| 10 | 48.5% (40.5% to 56.4%) | 59% | 57% (49% to 65%) | 46% | 2.3% | 5.0% |
<!--/-->

<!--scripted-heldout-noise0.4:baselines-->
| Method | Exact step, faults that change a recorded step | Exact step, faults in a model turn | False alarm |
| --- | ---: | ---: | ---: |
| firstfork, 5 runs per version | 30% | 36% | 1.8% |
| First mismatch, 1 run per version | 47% | 43% | 69.0% |
| Shadow 3.2.5 first divergence, 1 run per version | not scored | 43% | 69.0% |
<!--/-->

## What did not work

- **Development results were too optimistic.** Exact step at five trials was <!--scripted-development-noise0.2:exact_step5-->78%<!--/--> on development
  data and <!--scripted-heldout-noise0.2:exact-all5-->31.6%<!--/--> on held-out data. The development faults mostly happened in every run.
- **Without noise, the simple method wins.** If the agent always does the same thing, the first mismatch between two
  runs is the answer. Repeated trials only cost time.
- **The first suite test was wrong.** It added up scores that were all close to 1 and lost a clear signal. Development
  data exposed it before any held-out result was read; the protocol records the fix.
- **Different words count as different steps.** "Under 20" and "at most 19" are the same search but different
  arguments. This was most of the scripted noise. With the live model it was a small part: about 30% of pairs of clean
  runs took different steps, and still about 25% after such wording was made equal. In the cases we read, the
  rest were real differences, such as a limit off by one minute or arguments that the tool rejected.
- **The false alarm rate is far below the 5% allowed** for one scenario. With few trials the possible p-values are
  coarse, so the test is stricter than it needs to be and misses more.

## Limits

- The faults were injected by the author, who also wrote the tool. They are not natural regressions.
- One small agent, one domain, 20 held-out conversations of 2 to 7 steps. Long agent runs are untested.
- One live model at one temperature. Another model may vary more, or in other places.
- Draws reuse a pool of 24 clean and 12 faulty live runs per scenario (40 and 20 scripted), so they overlap and the
  ranges are approximate. At ten trials the live draws use almost the whole pool.
- 18 live runs ended in an error and count as behaviour of the agent: nine empty replies, eight stops for too many tool
  calls, and one request that the model server refused (HTTP 400), which may not be the agent's doing.
- Reply text is not compared.
- The tool shows where versions first depart. It does not show that this step *caused* a failure.

## Repeat it

```bash
cd case_study                       # after the setup in case_study/README.md
python collect.py scripted --split held-out --noise 0.2 --out traces/held-out
python score.py traces/held-out --out results/scripted-heldout-noise0.2.json --draws 40
python make_report.py
```
