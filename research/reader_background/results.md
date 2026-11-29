# Reader background: how much it changes responses, and a first optional input

Readers of different background respond differently on average, but in the data we have the difference rarely depends on the text in a way that repeats with new readers. Background mostly shifts a group's responses up or down as a whole. The one clear exception is answering questions about a passage in one's own field. An optional background input, tested on PoTeC's word-level eye movements, learned nothing that held on new textbook volumes, which is what the small and weakly reliable word-level differences predict. [Protocol](protocol.md) · [Group differences](../results/reader-background/differences.json) · [PoTeC model](../results/reader-background/potec-model.json)

## How large and how reliable the group differences are

For each response, the *mean difference* is the average over units of the difference between two groups' means. The *reliability of the difference* says whether the groups differ more on some units than on others in a way that would repeat with new readers; it runs up to 1, and 0 means the unit-to-unit variation of the difference is all reader sampling. Where the same readers answered many units it is a split-half estimate (readers split at random, Spearman–Brown corrected, 50 splits); for CWI, which has no reader identifiers, it is the moment estimate of the protocol. Intervals resample material families.

| Source, response | Groups | Units | Mean difference | Reliability of the difference |
| --- | --- | ---: | ---: | ---: |
| CWI, marked as hard | native − non-native | 29,433 | +0.008 [+0.01, +0.01] | 0.40 [0.38, 0.42] |
| StudentAnnotations, difficulty 1–5 | German only at home − other home language | 494 | −0.30 [−0.39, −0.20] | −0.09 [−0.40, 0.28] |
| Kerwer, comprehensibility 1–8 | upper − lower English test | 36 | +0.27 [+0.17, +0.35] | −0.54 [−2.51, 0.06] |
| Kerwer, frustration 1–5 | upper − lower English test | 36 | −0.20 [−0.27, −0.13] | −0.43 [−1.46, 0.12] |
| Kerwer, confusion 1–5 | upper − lower research familiarity | 36 | −0.04 [−0.14, +0.06] | 0.27 [−0.24, 0.56] |
| Nahatame, difficulty rating | upper − lower proficiency | 30 | −0.45 [−0.64, −0.25] | 0.46 [0.10, 0.68] |
| Nahatame, comprehension share | upper − lower proficiency | 30 | +0.044 [+0.03, +0.06] | −0.17 [−1.21, 0.16] |
| Nahatame, log fixation ms per word | upper − lower proficiency | 30 | −0.167 [−0.18, −0.15] | −0.56 [−1.74, 0.01] |
| PoTeC, log first-pass time | field matches text − not | 1,889 words | −0.029 [−0.07, +0.01] | 0.26 [0.20, 0.35] |
| PoTeC, first-pass regression | field matches text − not | 1,895 words | −0.002 [−0.01, +0.01] | 0.12 [0.00, 0.21] |
| PoTeC, word reread | field matches text − not | 1,895 words | −0.083 [−0.14, −0.04] | 0.20 [−0.01, 0.46] |
| PoTeC, log rereading time | field matches text − not | 1,895 words | −0.086 [−0.14, −0.02] | 0.14 [0.04, 0.29] |
| PoTeC, text question correct | field matches text − not | 36 questions | +0.15 [+0.06, +0.23] | **0.69 [0.40, 0.83]** |
| PoTeC, background question correct | field matches text − not | 36 questions | +0.13 [+0.05, +0.20] | **0.65 [0.54, 0.79]** |
| PoTeC, log first-pass time | graduate − undergraduate, field matches | 1,883 words | +0.007 [−0.01, +0.03] | −0.03 [−0.12, 0.07] |
| PoTeC, text question correct | graduate − undergraduate, field matches | 36 questions | +0.086 [+0.06, +0.12] | −0.23 [−0.97, 0.31] |

Negative estimates mean that the difference varies less from unit to unit than reader sampling alone would make it: the groups differ by about the same amount everywhere.

**Background shifts responses as a whole.** Most comparisons show a clear mean difference and no reliable variation of it. Readers with better English rate abstracts easier and are less frustrated; more proficient learners rate passages easier, answer more often correctly and look at each word about 15% less long; students at home only in German rate sentences easier. In each case the size of the shift hardly depends on which text it is. A model needs one offset per group for these, not a text-dependent term.

**Knowledge of the field changes which questions are hard.** In PoTeC, readers whose field matches the text answer its questions 15 points more often correctly, and the advantage is much larger on some questions than on others, with a reliability of 0.69 for questions about the text and 0.65 for background questions. This is the one place in the data where a background input would have a reliable, text-dependent target. It is a question-level response: 36 questions, three per passage.

**Word-level reading barely depends on the reader's field.** In PoTeC the difference between readers of the text's own field and others is weakly reliable at the word (0.12 to 0.26), although the word means themselves are reliable (0.88 to 0.96). Readers of their own field reread about 8 points less often but do not read words faster on the first pass. CWI's native and non-native annotators mark nearly the same words (correlation 0.77), and the difference between them reaches a reliability of 0.40.

**The knowledge-range idea is not supported in PoTeC by the rule fixed in advance.** Ordered as non-expert undergraduate, non-expert graduate, expert undergraduate, expert graduate, log first-pass time rises from the first to the second group (+0.029 [+0.005, +0.054]) and falls from the second to the third (−0.044 [−0.090, +0.004]); the fall's interval includes zero. Rereading and rereading time follow the same shape with the rise not supported. Graduates outside their field read slowest on the first pass, which fits the idea, but the ordering of the two non-expert groups by knowledge is itself an assumption.

## An optional background input on PoTeC

The reader takes the released reader's input (four depths of the frozen Qwen3.5-2B, layer norm, one map per depth into 64 values, tanh). One head forecasts each word's mean log first-pass time and first-pass regression rate. The optional input is one of four groups (field matches the text or not, by graduate or undergraduate). *Offset* adds one learned value per group and measure; *interaction* adds a group-specific linear term on the 64 values, so the difference between groups can change from word to word. Without background both terms are left out, and the same reader forecasts the pooled readers. Training weights the forecasts with and without background equally. Each word is forecast by a reader that never saw its textbook volume (seven folds); the texts never left this machine. Two seeds.

| Reader | Loss per reader, log first-pass time | Loss per reader, regression | Correlation over word × group, log first-pass time | Correlation of expert − non-expert difference, log first-pass time |
| --- | ---: | ---: | ---: | ---: |
| Text only | 0.854, 0.859 | 0.4265, 0.4266 | 0.58, 0.55 | — |
| Offset | 0.851, 0.861 | 0.4265, 0.4269 | 0.58, 0.55 | — |
| Interaction | 0.855, 0.861 | 0.4293, 0.4293 | 0.59, 0.57 | 0.03, 0.01 |

The loss is the per-reader negative log likelihood under the forecast (Gaussian for log time, Bernoulli for regression); lower is better. The attainable correlation of the difference is about 0.51, the square root of its reliability.

**The background input did not help.** Offset minus text-only is −0.003 [−0.012, +0.002] and +0.002 [−0.000, +0.008] for log first-pass time, and +0.0001 and +0.0003 with intervals around zero for regression. The interaction term made the regression forecast worse for both seeds (+0.0027 [+0.0016, +0.0035] and +0.0024 [+0.0010, +0.0036] over offset), and its forecast difference between groups is unrelated to the observed one (0.03 [−0.05, +0.17] and 0.01 [−0.05, +0.16]). The text-only forecast already follows which words take long (0.58 over word × group on new volumes).

This is the result the measurements predict: a group offset on these measures is near zero, and the word-to-word variation of the group difference is mostly reader sampling. The correlation of differences reported for the offset reader (−0.25) is not meaningful: a constant offset forecasts the same difference everywhere, and what varies is only how many graduates and undergraduates each word's groups pool.

## What follows

- **Use background as an offset where it shifts responses**: ratings and reading speed by language proficiency (Nahatame, Kerwer, StudentAnnotations). These need the reader-keyed rows, which the training packet does not hold; the reader-keyed rebuild (`reader_agreement/reader_keyed.py`) is the starting point.
- **Test the text-dependent input where it has a target**: answering questions in one's own field (PoTeC, reliability 0.69). That needs a head for question answering that sees the question and its options, with the 36 PoTeC questions as the only material; it is small for training and would serve better as a test of a background input trained elsewhere.
- **PoTeC's texts are licensed for display at UZH only.** Everything above ran on this laptop. Using PoTeC in a publication, or sending its texts to Colab, needs the permission the source note describes first.
