# Evaluation protocol

Written before the comparison code and before any scoring run. Changes made later are listed at the end.

## Research question

How many repeated trials do you need before you can say that one version of an agent behaves differently
from another, or worse, and at which step it first departs?

Sub-questions:

1. How do detection and step accuracy change with trials per version, and with how often the fault fires?
2. How often does the tool report a difference when both versions are identical?
3. Does comparing steps find a fault with fewer trials than comparing pass or fail alone?

The answer to 3 may be no.

## Terms

- **Run**: one execution of one scenario by one version. **Trial**: a repeat of the same scenario.
- **Step**: one tool call, or the reply or error that ends a turn. Steps count from 1 across the conversation.
- **Field**: what differs at a step. `extra` (a step the other version does not have), `name` (which tool, or no
  tool), `args`, or `result` (status and returned data).
- **True step**: the step where the injected fault first changed something the trace records. The fault
  injector logs it when it fires; nobody labels it afterwards. If trials of a pair fire at different steps, the
  most common one is the truth.

## Metrics

For every (fault, scenario) pair where the fault fired in at least one trial, and n trials per version:

| Metric | Definition |
|---|---|
| Detection rate | Share of pairs where a change is reported at level 0.05 |
| Exact step | Share of **all** pairs where the reported step equals the true step. A missed fault counts as wrong. |
| Exact step when detected | The same, over detected pairs only |
| Within one step | Share of all pairs where the reported step is at most one away |
| False alarm, per scenario | Share of A-versus-A comparisons of one scenario that report a change |
| False alarm, per suite | Share of A-versus-A comparisons of all scenarios that report a change |
| Outcome-only detection | Share of pairs where a one-sided Fisher test on pass or fail reaches 0.05 |

n is 2, 3, 4, 5, 6, 8 and 10. Each value averages repeated random draws of n trials per version.

**Main number, fixed now:** exact step over all held-out pairs at n = 5, reported next to the per-scenario false
alarm rate at n = 5.

## Baselines

- **First mismatch on one pair**: one random A run and one random B run; the first position where name,
  arguments or result differ.
- **Shadow** (`shadow-diff`, Apache-2.0): its own `first_divergence` on the same single pairs. It compares model
  turns, so it is scored only on faults visible in a model turn (`extra`, `name`, `args`).

Both use one run per version, so their rates do not depend on n.

## Development and held-out data

Whole scenarios and whole fault types are held out, not only random seeds.

| | Development | Held out |
|---|---|---|
| Scenarios | 10 | 20 |
| Fault types | search ignores the calorie limit; time limit dropped; repeated search | skipped call; wrong tool; intermittent tool error; wrong figure in a result; lost ingredient; wrong day in a plan; wrong number in the reply |

Settings may be changed after looking at development results. Held-out results are produced once the settings are
frozen. If anything changes after that, it is recorded below together with both sets of results.

The wrong-number-in-reply fault changes no recorded step. The step comparison should miss it, and it is included
to show that.

## What this cannot show

Injected faults are not natural regressions. They are chosen by the author, usually affect one step, and may be
easier or harder to find than real ones.

## Changes after this version

Items 1–7 were made before any held-out result was produced.

1. **Two sources of runs.** The first version did not say which model drives the agent. A *scripted* model follows a
   fixed script per scenario and adds random rewording and extra steps, at noise 0, 0.2 and 0.4. It is
   cheap, anyone can repeat it, and its noise level is known, but the noise is invented. A *live* model
   (`google/gemma-4-e4b`) is realistic but slow. They are reported separately and never averaged. Scripted noise
   0.2 is the scripted main condition. If live results exist they are the headline.
2. **Test statistic**, chosen on development data. The first version compared the largest gap over columns. The
   current one scores each column against its own spread first (Westfall-Young min-p). Exact step at n = 5 on
   development data went from 0.761 to 0.781, and per-scenario false alarms stayed at 0.010 (20 draws).
3. **Shadow's answer counts as right if either side's turn matches the true step**, and reply wording is replaced by
   a constant, since firstfork ignores it too.
4. **Suite-level test**, fixed after development data showed a mistake. Item 2 had left it adding up scores that are
   all close to 1, so three clearly changed scenarios among ten were found in only 55% of draws at n = 5. It
   now uses Fisher's method. On the same data: 100%. A held-out run had been started with the old
   version; it was stopped before it printed or saved anything, and this change was made without seeing any of it.
5. The clean agent gets five times as many draws as each fault, because false alarms are rare and need more
   draws to measure.
6. **Live runs**, written after 20 live development runs used only to measure speed, and before any live held-out run.
   Model `google/gemma-4-e4b` in LM Studio, temperature 0.7, a different seed for every run, four requests at a time.
   All 20 held-out scenarios and all seven held-out faults, with 24 clean runs and 12 runs per fault for each scenario
   (the scripted pools were 40 and 20) because one laptop GPU makes them slow. Same sizes, 40 draws, same metrics and
   same main number. The comparison code stays as it was for the scripted held-out results. A failure of the model
   server stops the collection and is not saved as a run. The live development set (12 clean, 6 per fault) only checks
   that the pipeline works.
7. **The repeated-search fault is unfair to Shadow**, found on live development data. When B asks for the same search
   twice, either copy can be called the extra one. Our true step is the second copy; Shadow usually names the first and
   is counted wrong. This fault is only in the development set, so held-out numbers are not affected, and no
   development number for Shadow is quoted in the report.
8. **2 January 2027, correction after publication.** The scorer left out reply-only faults from the main number.
   The step comparison ignores reply text by design. These pairs now count as misses in exact step over all held-out
   pairs where the fault fired. The published rates are kept for faults that change a recorded step. At five trials
   per version, with 95% bootstrap intervals over pairs:

   | Runs | Published subset | All fired pairs |
   |---|---|---|
   | Live | 40% of 64 (31% to 49%) | 31.5% of 82 (23.8% to 39.8%) |
   | Scripted, noise 0.2 | 37% of 82 (29% to 46%) | 31.6% of 97 (24.7% to 39.2%) |
   | Scripted, noise 0 | 50% of 64 (41% to 59%) | 40.9% of 79 (32.2% to 50.0%) |
   | Scripted, noise 0.4 | 30% of 84 (22% to 38%) | 25.4% of 99 (18.6% to 32.4%) |
