# Reader background as an optional input

Readers with different background respond differently to the same text, and the project wants a model that can take a reader's background when it is known. Before building one, we measure how large and how reliable the differences between reader groups are in the data we have, and then test one design of an optional background input on PoTeC, the one source that crosses readers' knowledge with the domain of the texts. We fixed this note on 29 November 2026, before computing any of the quantities below.

## Sources and groups

Only groups recorded before reading, or fixed by recruitment, are used.

| Source | Response | Unit | Groups compared | Material family |
| --- | --- | --- | --- | --- |
| CWI (English News, WikiNews, Wikipedia; train and dev files of the 2018 release) | Marked the target as hard | Target phrase in its sentence | Ten native against ten non-native annotators | The sentence's document (HIT) where the file gives it, otherwise the sentence |
| StudentAnnotations (career-guide subset prepared in `guide-v1`) | Rating of how hard a sentence was to understand, 1–5 | Sentence | Readers whose home language is only German against readers with another home language | Sentence |
| Kerwer | Comprehensibility (1–8), confusion and frustration (1–5) after an abstract | Abstract version | Upper against lower half of the pre-reading English test (E-PA), and of research familiarity, split at the median of the 166 readers | The study (12) |
| PoTeC | Log first-pass reading time (FPRT > 0), first-pass regression, rereading, log rereading time (RRT > 0) per word; text and background questions answered correctly | Word; question | Readers whose discipline matches the text's domain (*expert*) against the others; within experts, graduate against undergraduate | The textbook volume (seven), as in the source note |

**Amendment before computing Nahatame.** After the first four sources were computed, we found that Nahatame's public OSF release (`df_individual.csv`, node t75nh) gives each reader's English proficiency score with their difficulty rating, comprehension share and total fixation time per passage. We add it with the same rule: readers above against at or below the median proficiency, the passage as unit and as family, and the fixation time as log milliseconds per word of the passage.

## How large and how reliable a group difference is

For each response, unit and pair of groups, *d* is the difference between the two group means of the unit, and its sampling variance is the sum of each group's variance between readers divided by its number of readers (a group with one reader in a unit borrows the pooled variance of that group). Over units that have both groups, counted equally:

- **Mean difference**: the average of *d*, which says whether one group responds differently overall.
- **Reliability of the difference**: the share of the variance of *d* across units that is not sampling, (variance of *d* − mean sampling variance) / variance of *d*. It says whether the groups differ *more on some units than on others* in a way that would repeat with new readers, which is what a background input must forecast beyond a constant offset.
- **Agreement between groups**: the correlation of the two groups' unit means, against the reliability of the pooled unit means.

Intervals are 95% percentile intervals from 2,000 resamples of material families.

**Amendment after the first computation, before any model was fitted.** Where the same readers respond to many units (Kerwer, Nahatame, PoTeC, StudentAnnotations), a reader's stable tendency cancels from the between-unit variance of *d* but not from the sampling variance, so the formula above can fall far below zero (−2.8 for Nahatame's fixation time). For these sources the reliability of the difference is instead estimated by splitting the readers at random into two halves, computing *d* per unit in each half, correlating the two across units and applying the Spearman–Brown correction; we average 50 random splits and take the interval from 500 resamples of families, each with 10 splits. CWI has no reader identifiers and keeps the formula above. A group difference counts as a usable target for a background input when its reliability is at least 0.5 with an interval above 0.25; otherwise only the mean difference is a target.

## Hypothesis about the knowledge range

The project's working idea is that difficulty peaks for content inside the reader's knowledge range: trivial content is skimmed, content far beyond the reader does not register. PoTeC orders readers of a text by knowledge as non-expert undergraduate, non-expert graduate, expert undergraduate, expert graduate. The idea predicts that a measure of effort (log FPRT, regression, rereading, log RRT) is highest at an intermediate group rather than falling steadily with knowledge. We report each group's mean, the three adjacent differences with family intervals, and read the idea as supported for a measure if one adjacent difference is positive and a later one negative, both with intervals that exclude zero. Readers also differ by level of study outside their field, so this ordering is an assumption, stated here before the data are seen.

## An optional background input, tested on PoTeC

PoTeC's texts are licensed to UZH for display only; the forecasts below run on this laptop, the texts never leave it, and no text or state is committed.

**States.** The frozen FP32 Qwen3.5-2B reads each of the twelve texts once; at the last token of every word we keep the states after layers 6, 12, 18 and 24, as the released reader does. Words are aligned to PoTeC's sentence and word indices by splitting the text's sentences on whitespace; a text whose word counts do not match the reading measures is reported and left out.

**Targets.** For each word and each of the four groups (discipline match × level of study) the mean log FPRT and the first-pass regression rate, with the number of readers. The pooled mean over all readers of the word is the target without background.

**Three readers**, each with the released reader's input (layer norm, one linear map per depth into 64 values, tanh) and one head per measure:

1. *Text only*: the head reads the 64 values; it is fitted to the pooled targets and forecasts the same value for every group.
2. *Background offset*: as 1, plus one learned offset per group and measure.
3. *Background interaction*: as 2, plus a group-specific linear term on the 64 values, so the group difference can change from word to word. An empty background uses no offset and no interaction term, so the reader without background is reader 1.

All three use Gaussian loss for log FPRT and binomial loss for the regression rate, weighted by readers, with AdamW, weight decay 1 on the projection and 4 on the heads and interaction terms, dropout 0.5 on the input, and the step with the lowest loss on a validation volume inside the training volumes.

**Evaluation** by leaving one textbook volume out at a time (seven folds), so every word is forecast by a reader that never saw its volume. On the held-out words we report, per measure: the correlation of forecast and observed group means over word × group; the correlation of the forecast *expert − non-expert* difference with the observed one, word by word, against its attainable value from the reliability of that difference; and the Gaussian or binomial loss per reader. Intervals resample volumes. The background input helps if reader 3 beats reader 2, or reader 2 beats reader 1, on the loss with an interval that excludes zero; it forecasts which words differ between groups only if the correlation of differences under reader 3 is positive with an interval above zero.
