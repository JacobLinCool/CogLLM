# How far each forecast is from what reader agreement allows

Readers agree far more on some responses than on others, and that difference decides what a model can be asked to reproduce. Judged against the limit that agreement sets, the first released checkpoint reaches about a fifth of the attainable correlation on the endpoints where readers agree, because its forecasts barely vary from one text to the next. Refitting the readouts on the full width of the final layer raises that share to about two thirds on the same development rows. Weighting endpoints by reliability left the result unchanged, and sharing one projection across sources brought no gain over giving each source its own. Sharing did not help sources with little material either, and a projection learned from the text alone, without responses, lost much of what the responses need. The sources mostly measure different things; where several rate difficulty, their readers largely agree, and the few disagreements look like failures of models of narrow studies rather than disagreement among readers. Reading four depths of the backbone instead of its final layer closes a further part of the gap, most clearly on the endpoints that more material had stopped improving. Token features added on top of the four depths brought no measurable gain, and neither did training low-rank updates inside the backbone in the one setting we ran. Among the sources not yet in the packet, the responses on which readers agree all sit in sources whose usage rights are not settled. [Protocol](protocol.md) · [Agreement by endpoint](../results/reader-agreement/agreement.json) · [Laptop scores](../results/reader-agreement/scores-local.json) · [Colab scores](../results/reader-agreement/scores-colab.json) · [Adapted-arm scores](../results/reader-agreement/scores-adapted.json)

In this document *the released checkpoint* means that first release, v0.1.0, which was withdrawn on 28 November 2026. The reader released since then is the four-depth reader of seed 2718 described below.

## How much readers agree

The packet holds 62 endpoints from 24 sources. For each endpoint we split the variance of one response into the part that depends on the unit (a text position or version) and the part that remains between readers of the same unit. *Agreement* is the first part as a share of the total. *Reliability* is the share of the variance of the observed unit means that reflects real differences between units. Both run from 0 to 1, and higher is better. [Definitions and estimators](protocol.md#agreement-and-reliability)

Agreement spans more than an order of magnitude. A reader's rating of how hard a sentence was depends on the sentence for about half of its variance. Whether a reader answers a comprehension question correctly depends on the text for less than a tenth.

| Tier | Endpoints | Sources | Examples (agreement, reliability) |
| --- | ---: | ---: | --- |
| Readers agree | 15 | 11 | Sentence difficulty rating, Yadav (0.55, 0.91); first report of a contradiction, Frick (0.35, 0.95); marking a hard word, CWI (0.34, 0.87) |
| Clean mean | 17 | 9 | Confusion after a summary, Kerwer (0.18, 0.92); text easiness coefficient, CLEAR (–, 0.76) |
| Half noise | 8 | 5 | Sentence ease in medical abstracts, PLABA (0.29, 0.55); marking a contradicting word, SCARECROW (0.11, 0.55) |
| Mostly noise | 18 | 8 | Correct answer after reading, Turkish (0.08, 0.38); answers to sentence questions, Czech (0.02 to 0.08, 0.25 to 0.50) |
| Unknown | 4 | 4 | CompLex, RACE, OneStopQA and the Turkish sentence pairs carry one response or one published mean per row |

Reliability depends on the number of readers as much as on agreement. Kerwer has moderate agreement but about 55 readers per version, so its means are clean. PLABA has comparable agreement but three readers per sentence, so close to half of the variance between its sentence means is reader sampling. A perfect model would correlate with those sentence means at about 0.74.

A reliable endpoint can still carry no signal for the contrast a study was built for. In Currie, reliability across texts is 0.93, but between the two versions of the same text it is 0.04 [0.00, 0.41]. The data can teach which texts make a contradiction easy to notice. They cannot teach the effect of moving the contradicting sentence nearer or farther.

## Check against raw trials with reader keys

The packet has no reader keys, so the estimator treats the readers of a unit as exchangeable. We rebuilt the units from raw trials wherever the local files identify readers and estimated reliability by splitting readers into random halves. Of 51 comparable records, 46 agree with the packet estimate within 0.05, and the median absolute difference is 0.012. The one difference above 0.10 is an endpoint with no reliable signal under either estimate. A reader's stable tendency to respond high or low reaches 62% of the variance between readers of a unit, for the confidence rating in Qiao. Apart from the no-signal endpoint, the two estimates still differ by at most 0.08, because the unit means are already clean or the readers only partly overlap between units. [Reader-keyed check](reader_keyed.py) · [Split-half values](../results/reader-agreement/reader-keyed.json)

The check exposed one fault in our first estimator. It understated reliability where the number of readers varies with the unit mean, giving 0.81 for first backward movements against a split-half value of 0.96. The protocol records the corrected estimator, which gives 0.97. [Amendment](protocol.md#amendments-before-the-colab-run)

Regrouping raw answers by question gives a split-half reliability of 0.46 for RACE and 0.27 for OneStopQA. Sentence pairs judged more than once give 0.31 for the Turkish comparison. All three would fall in the last tier. CompLex publishes one mean per target, so it has no estimate. Nine records have no reader keys in the local files: AmbiStory, SCARECROW, both CWI endpoints, the three TextComplexityDE endpoints, CLEAR and CompLex.

## Sources outside the packet

Nine catalogued sources have raw responses on this machine and are not among the 24 sources of the packet. We measured them with the same estimator to see which would be worth adding. The table lists the main response type of each kind; variants and the reasons for the five skipped records are in the result file. [Script](outside_packet.py) · [Values](../results/reader-agreement/outside-packet.json)

| Source | Response | Units | Readers per unit | Agreement | Reliability | Tier |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Beukers | Chose the correct next event of a story | 1,554 | 8 | 0.01 | 0.03 | Mostly noise |
| Core Vocabulary | First correct guess of a masked word as sentences are added | 576 | 37 | 0.11 | 0.69 | Half noise |
| Core Vocabulary | Correct guess of a masked word from one sentence | 192 | 332 | 0.16 | 0.98 | Clean mean |
| nCloze | Correct word for a blank, teacher's options | 219 | 16 | 0.07 | 0.56 | Half noise |
| nCloze | Correct word for a blank, generated options | 876 | 4 | 0.12 | 0.28 | Mostly noise |
| ACT ‡ | First correct answer as clue words are added | 300 | 85 | 0.13 | 0.86 | Clean mean |
| Nahatame ‡ | Difficulty rating of a passage | 30 | 41 | 0.23 | 0.92 | Clean mean |
| Nahatame ‡ | Share of questions on a passage answered correctly | 30 | 41 | 0.07 | 0.75 | Clean mean |
| Nahatame ‡ | Log of total fixation time on a passage | 30 | 41 | 0.50 | 0.98 | Readers agree |
| PoTeC ‡ | Correct answer to a question on the passage | 36 | 74 | 0.13 | 0.92 | Clean mean |
| PoTeC ‡ | Correct answer to a background question | 36 | 74 | 0.13 | 0.92 | Clean mean |
| PoTeC ‡ | Correct answer to a passage question without the passage | 36 | 35 | 0.19 | 0.89 | Clean mean |
| PoTeC ‡ | Eyes moved back from the word in its first reading | 1,895 | 75 | 0.12 | 0.91 | Clean mean |
| PoTeC ‡ | Log time on the word in its first reading | 1,895 | 59 | 0.34 | 0.96 | Readers agree |
| PoTeC ‡ | Word looked at again after its first reading | 1,895 | 75 | 0.09 | 0.88 | Clean mean |
| PoTeC ‡ | Log time on the word after its first reading | 1,895 | 51 | 0.27 | 0.95 | Readers agree |
| SALT ‡ | Judged that the event mentioned later happened first | 288 | 5 | 0.61 | 0.89 | Readers agree |
| SALT ‡ | Rated how likely the other order is | 288 | 5 | 0.37 | 0.74 | Half noise |
| SALT ‡ | The authors' eight-level order scale | 288 | 5 | 0.72 | 0.93 | Readers agree |
| SALT ‡ | Log reading time of a region of the text | 864 | 30 | 0.27 | 0.92 | Readers agree |
| SALT ‡ | Correct answer to the question after the text | 72 | 30 | 0.32 | 0.93 | Readers agree |
| SALT ‡ | Log time to answer the question after the text | 72 | 30 | 0.17 | 0.86 | Clean mean |

‡ The catalog marks the usage rights of this source as not settled.

**The responses on which readers agree all sit in sources whose rights are not settled.** SALT, PoTeC and Nahatame hold all seven new response types of the first tier, and together with ACT nine more with clean means. The catalog records an open rights question for each of the four. For PoTeC it records a restriction on relicensing the textbook passages and no basis yet for using the full texts in the cloud, which is where the job runs now. Among the sources that are free to use, one response type gives clean means, and its unit is a word with a set of sentences, not one fixed text.

**Three sources would not help as they stand.** In Beukers every probe carries a newly invented name, so few readers saw the same text and the means per text are noise. The nCloze blanks with generated options have four readers each. Kangoo publishes how many students marked a word but not how many answered the page, so no rate can be formed. The ninth source, `larrc`, is the Currie endpoint already in the packet: its record reproduces the packet's agreement and reliability exactly, which also confirms that the new script builds units the way the packet does.

**Time measures need a control for length before they count.** Passage, region and word times differ largely because the units differ in length. We did not adjust for it, so the high reliabilities of the time measures overstate how much they would teach about reading.

**Two of these sources record reader background.** PoTeC records each reader's field and level of study, and Nahatame a reading proficiency score. Both were ignored here. They are the places where a difference between kinds of readers could be measured against a reliable target. How many readers of each kind a unit has remains to be counted.

Raw trials identify readers in all of these sources, so each record also has a split-half reliability. The two estimates differ by a median of 0.007 and by at most 0.10, on one Beukers variant where most units have a single response.

## The released checkpoint against the limit

A forecast is scored by its correlation with the observed unit means on development rows. The *attainable correlation* is the square root of the reliability of those rows, and the *attained share* is the correlation divided by it. A share of 1 means the forecast is as good as reader sampling allows, and 0 means it is unrelated to the readers. Small development sets can push it below 0 or above 1. [Scoring rule](protocol.md#scoring-a-forecast)

The released checkpoint attains 0.21 on the first tier: a mean correlation of 0.21 where 0.95 is attainable, over the 13 endpoints with enough development material. It attains 0.37 on the clean-mean tier. Its forecasts are close to constant on most endpoints. On AmbiStory the forecast ratings have a standard deviation of 0.03 across development units, where the observed means have 1.19. Likelihood against a baseline, the earlier yardstick, does not show this, because a near-constant forecast with a well-fitted spread already has a likelihood close to that of a much better forecast. [Released scores](../results/reader-agreement/released-scores.json)

## Refitting on the full final layer

We refitted every endpoint jointly on the archived final-layer states of the frozen backbone, at full width, with the registered likelihoods and the split fixed in the protocol. Each arm ran with two seeds on a laptop. The table gives the mean attained share per tier, with the two seeds in brackets.

| Arm | Readers agree | Clean mean | Half noise | Mostly noise |
| --- | ---: | ---: | ---: | ---: |
| Released | 0.21 | 0.37 | 0.12 | 0.03 |
| Wide, equal | 0.63 (0.63, 0.63) | 0.47 (0.48, 0.45) | 0.36 (0.35, 0.37) | 0.31 (0.29, 0.33) |
| Wide, by reliability | 0.63 (0.63, 0.64) | 0.44 (0.47, 0.42) | 0.34 (0.35, 0.34) | 0.34 (0.29, 0.38) |
| Separate sources | 0.67 (0.66, 0.68) | 0.45 (0.43, 0.46) | 0.35 (0.31, 0.38) | 0.24 (0.23, 0.25) |

The tier means cover 13, 9, 8 and 13 endpoints. The mean attainable correlations are 0.95, 0.92, 0.79 and 0.60.

**The refit is better than the released checkpoint where readers agree.** On the first tier the difference is between +0.42 and +0.46 across the six runs, and every 95% interval lies above +0.33. The protocol's criterion for the first tier is met. On the clean-mean tier the differences are +0.04 to +0.11 with intervals from about −0.45 to +0.46, so that tier neither confirms nor contradicts the gain. Intervals resample development families with the same draws for both models and treat endpoints as fixed.

**Weighting by reliability changed nothing measurable.** Against equal weights, the first-tier difference is −0.004 [−0.012, +0.006] for one seed and +0.006 [−0.004, +0.016] for the other.

**Sharing a projection across sources did not help where readers agree.** Separate projections score +0.033 [+0.004, +0.061] and +0.038 [+0.017, +0.065] above the shared projection on the first tier. On the mostly-noise tier the shared projection is ahead by 0.06 and 0.13, with intervals that include zero. With a frozen backbone read at its final layer, we therefore have no evidence that the sources help each other on the responses that matter most. [Paired differences](../results/reader-agreement/scores-local.json)

### The same comparisons on every material family

The fixed split leaves a median of seven development families per counted endpoint, which cannot resolve differences of a few hundredths. We therefore cross-fitted the three arms: the families of each endpoint were dealt into five folds, and each fold was forecast by a model fitted on the other four. Every row then has a forecast from a model that never saw its family, and the median counted endpoint has 35 families. One seed per arm.

| Arm | Readers agree | Clean mean | Half noise | Mostly noise |
| --- | ---: | ---: | ---: | ---: |
| Wide, equal | 0.64 | 0.28 | 0.31 | 0.28 |
| Wide, by reliability | 0.64 | 0.29 | 0.31 | 0.28 |
| Separate sources | 0.65 | 0.29 | 0.36 | 0.32 |

The tier means cover 14, 13, 8 and 17 endpoints.

Weighting by reliability has no effect on any tier. Against equal weights the differences are −0.005 [−0.016, +0.006], +0.011 [−0.028, +0.045], −0.004 [−0.042, +0.029] and +0.000 [−0.034, +0.034].

Sharing a projection brings no gain on any tier. Separate projections are +0.014 [−0.005, +0.034] above the shared one on the first tier, so the advantage seen on the fixed split is not confirmed there. They are +0.053 [+0.004, +0.105] above it on the half-noise tier and +0.036 [−0.003, +0.084] on the mostly-noise tier.

The clean-mean tier is farther from its limit than the fixed split suggested. With 13 endpoints counted where the fixed split had nine, the refit attains 0.28 to 0.29. [Cross-fitted scores](../results/reader-agreement/scores-crossfit.json) · [Cross-fitting code](crossfit.py)

The correlations on the first tier show where the remaining gap lies. The dagger marks an endpoint with too little development material to enter the tier mean.

| Endpoint | Units | Families | Attainable | Released | Wide, equal | Wide, by reliability | Separate sources |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ambistory_joint` | 804 | 71 | 0.91 | −0.02 | 0.19 | 0.20 | 0.30 |
| `blott_2021_sentence_end_sense` | 48 | 12 | 0.97 | 0.08 | 0.57 | 0.59 | 0.55 |
| `context_first_readback` | 494 | 7 | 1.00 | 0.54 | 0.94 | 0.93 | 0.98 |
| `cwi_native_marked` | 1548 | 7 | 0.93 | 0.17 | 0.50 | 0.51 | 0.64 |
| `cwi_nonnative_marked` | 1548 | 7 | 0.93 | 0.16 | 0.48 | 0.48 | 0.60 |
| `first_readback_risk` | 415 | 16 | 0.98 | 0.61 | 0.78 | 0.78 | 0.77 |
| `frick_first_report` | 118 | 4 | 0.97 | −0.04 | 0.52 | 0.52 | 0.54 |
| `kerwer_comprehensibility` † | 6 | 2 | 0.98 | −0.29 | 0.83 | 0.78 | 0.73 |
| `textcomplexityde_complexity` | 125 | 4 | 0.93 | 0.12 | 0.68 | 0.69 | 0.70 |
| `textcomplexityde_lexical_difficulty` | 125 | 4 | 0.91 | 0.00 | 0.63 | 0.64 | 0.66 |
| `textcomplexityde_understandability` | 125 | 4 | 0.91 | 0.03 | 0.65 | 0.65 | 0.66 |
| `yadav_full_sentence_difficulty` | 32 | 4 | 0.96 | 0.32 | 0.70 | 0.70 | 0.67 |
| `yadav_paced_words_difficulty` | 32 | 4 | 0.98 | 0.38 | 0.62 | 0.62 | 0.64 |
| `zhan_remention` | 14 | 7 | 0.97 | 0.35 | 0.58 | 0.55 | 0.59 |

Where a reader first moves back in a text is almost at its limit. Whether a story fits a given sense of a word (AmbiStory) and which words a reader marks as hard (CWI) remain far below theirs. Two endpoints of the clean-mean tier fell after the refit: the time readers took to press a key in Frick, from 0.43 to between −0.11 and 0.20, and the end-of-text acceptability judgment in the readback study, from 0.48 to between 0.08 and 0.30 on eight units.

The first training settings stopped after 200 steps, because a few small endpoints overfitted and drove the summed validation loss up while most endpoints were still improving. Between steps 200 and 700 the validation loss of the OneStopQA answer choice rose by 0.48 nats per response. Stronger weight decay and dropout, chosen on validation families alone, moved the stopping point to 1,100 to 1,200 steps. The first-tier score was 0.63 under both settings. [Fitting records](../results/reader-agreement/local)

## Why the refit is better

The released checkpoint and the refit differ in three ways: the input, the shared layer between the input and the endpoint heads, and the training procedure. We trained the four combinations of input and shared layer with one trainer, one seed and the same split. Each cell used the better of two regularisation settings by validation loss. The table gives the attained share on the first tier.

| Input | Six shared states of 12 values (released layout) | One shared vector of 64 values (refit layout) |
| --- | ---: | ---: |
| 48 inherited coordinates of the final layer | 0.28 | 0.34 |
| All 2,048 coordinates of the final layer | 0.61 | 0.64 |

The released checkpoint as trained scores 0.21 in the top-left cell's configuration.

**Most of the gain comes from the input.** With the released layout, moving from the 48 coordinates to the full final layer adds +0.34 [+0.28, +0.40]. The layout adds +0.03 [+0.01, +0.05] on top of that. Retraining the released configuration with our trainer adds +0.06 [−0.01, +0.16], which is not distinguishable from zero.

**The 48 coordinates were fixed before these endpoints were seen.** They are a linear projection of the final layer that earlier work fitted on three token-level tasks and then froze; the released checkpoint could only correct it by a residual whose norm was capped at 0.10. The refit also squeezes the state into a few dozen values, 64 of them, but it learns that projection from all 62 endpoints. The size of the squeeze is therefore not the cause. On the 48 coordinates the forecasts do best on the endpoints closest to those earlier tasks: first backward movements reach 0.75 to 0.78 of an attainable 0.98. German sentence complexity reaches at most 0.16 from the 48 coordinates and 0.64 to 0.68 from the full layer. [Projection provenance](../adaptive_joint/cache.py) · [Residual cap](../adaptive_joint/retention.md)

**The released training also held the forecasts close to constant.** On fitting rows of the first tier, the released forecasts vary 0.05 times as much as the observed means (median over endpoints), and correlate with them at 0.23. The same input and layout under our trainer give 0.28 and 0.55. That freer fit helped little on development rows, which is why the input and not the trainer carries the gain. [Ablation scores](../results/reader-agreement/scores-ablation.json) · [Ablation code](ablation.py)

## What limits the refit

Two checks on the wide arm show where the remaining distance to the limit comes from. Both use one seed.

**The fit is short of the limit on the rows it was trained on, and loses again on new material.** Over the 13 counted endpoints of the first tier, the mean correlation is 0.78 on fitting rows and 0.60 on development rows, where 0.95 is attainable.

**More material of the same kind has nearly stopped helping.** We refitted on nested subsets of the fitting families. The first-tier share rises by +0.10 and +0.09 for the first two doublings, and by +0.03 [−0.00, +0.06] for the last.

| Share of fitting families | 12.5% | 25% | 50% | 100% |
| --- | ---: | ---: | ---: | ---: |
| Attained share, readers agree | 0.41 | 0.52 | 0.61 | 0.63 |
| Attained share, clean mean | 0.13 | 0.26 | 0.48 | 0.47 |

The endpoints split into two groups. Marking a hard word (CWI) stays at 0.48 from a quarter of the material onward against an attainable 0.93, and German sentence complexity moves from 0.65 to 0.68 against 0.93. For these the final-layer state is the limit, and more texts of the same kind would not help. The controlled experiments with few materials are still rising at full data: Yadav's sentence difficulty goes 0.35, 0.65, 0.71, Frick's first report 0.43, 0.51, 0.54, and Zhan's re-mention 0.10, 0.33, 0.56. These are the endpoints that sharing across sources should help, and so far it does not; a direct test [follows below](#training-with-other-sources-when-a-source-has-little-material). [Learning-curve scores](../results/reader-agreement/scores-learning-curve.json)

**Reader background is present in the data but weak at this sample size.** CWI records the same words for native and non-native readers. The two groups' marking rates correlate at 0.78 across words, and the difference between them has a reliability of 0.39 [0.34, 0.44] with ten readers per group. A model of background would have a real target here, in the mostly-noise range.

## Reading four depths of the backbone

The learning curve pointed at the final-layer state as the limit for several endpoints. We therefore fitted the same reader on the states at depths 6, 12, 18 and 24 of the 24 layers, with one projection per depth feeding the one shared vector. Two further arms add token features at each stop: the mean final-layer state over the tokens of the word that ends there, and five numbers that include the word's surprisal. All arms ran in one job on a Colab L4, from a single FP32 read of every text. The table gives the mean attained share per tier on the development rows, with the two seeds in brackets.

| Arm | Readers agree | Clean mean | Half noise | Mostly noise |
| --- | ---: | ---: | ---: | ---: |
| Released | 0.21 | 0.37 | 0.12 | 0.03 |
| Wide (final layer) | 0.63 | 0.50 | 0.38 | 0.29 |
| Wide with token features | 0.66 (0.65, 0.67) | 0.53 (0.51, 0.55) | 0.39 (0.39, 0.39) | 0.32 (0.33, 0.32) |
| Layers (four depths) | 0.74 (0.73, 0.75) | 0.65 (0.64, 0.65) | 0.43 (0.47, 0.40) | 0.34 (0.30, 0.38) |
| Layers with token features | 0.73 (0.73, 0.74) | 0.65 (0.68, 0.61) | 0.48 (0.51, 0.45) | 0.38 (0.43, 0.34) |

The tier means cover 13, 9, 8 and 13 endpoints, as in the laptop table. The wide arm ran with one seed on the L4 as a consistency check. It differs from the laptop arm of the same seed by +0.004 [−0.008, +0.023] on the first tier, so the laptop arm stands in as the reference for the second seed.

**Reading four depths is better than reading the final layer.** On the first tier the layers arm is +0.094 [+0.053, +0.136] and +0.117 [+0.075, +0.158] above the wide arm of the same seed. Against the released checkpoint the difference is +0.52 and +0.54, with both intervals above +0.42, and the clean-mean tier is not lower, so the protocol's criterion is met. On the clean-mean tier the gain over the wide arm is +0.15 [−0.04, +0.32] and +0.24 [+0.13, +0.49]. It is clearer there within material families, where the wide arm attains 0.32 and the layers arm 0.64 and 0.65. The two noisier tiers show no difference that both seeds support.

**The forecast distributions tell the same story as the correlations.** The correlation rewards only the order of the unit means, so we also scored each forecast distribution by the likelihood of the development responses under the endpoint's registered likelihood. Both layers readers have a lower negative log likelihood than the released checkpoint on all 14 endpoints of the first tier, and on 53 and 52 of the 57 endpoints with development rows. The released checkpoint is furthest off on the first report of a contradiction in Frick, at 7.37 nats per response against 1.25 and 1.22, but the count of endpoints does not depend on that one. [Likelihood by endpoint](../results/reader-agreement/likelihood-development.json) · [Likelihood code](likelihood.py)

**The gain falls where more material had stopped helping.** The learning curve left marking a hard word (CWI) flat from a quarter of the material onward. Its correlation rises from 0.52 to 0.56 on the final layer to 0.67 to 0.70 on four depths. Judging whether a story fits a sense of a word (AmbiStory) rises from 0.26 to 0.40 and 0.44. The time readers took to press a key in Frick, which had fallen after the first refit, rises from 0.33 to 0.64 and 0.74. The German sentence ratings move by only a few hundredths, so neither more material nor more depths explains their remaining distance to the limit.

| Endpoint | Attainable | Released | Wide | Layers | Layers with token features |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ambistory_joint` | 0.91 | −0.02 | 0.26 | 0.40, 0.44 | 0.42, 0.39 |
| `blott_2021_sentence_end_sense` | 0.97 | 0.08 | 0.54 | 0.65, 0.62 | 0.65, 0.64 |
| `context_first_readback` | 1.00 | 0.54 | 0.94 | 0.96, 0.95 | 0.94, 0.95 |
| `cwi_native_marked` | 0.93 | 0.17 | 0.56 | 0.70, 0.70 | 0.70, 0.71 |
| `cwi_nonnative_marked` | 0.93 | 0.16 | 0.52 | 0.67, 0.70 | 0.69, 0.68 |
| `first_readback_risk` | 0.98 | 0.61 | 0.79 | 0.86, 0.87 | 0.85, 0.84 |
| `frick_first_report` | 0.97 | −0.04 | 0.49 | 0.55, 0.61 | 0.54, 0.63 |
| `textcomplexityde_complexity` | 0.93 | 0.12 | 0.68 | 0.70, 0.73 | 0.74, 0.69 |
| `textcomplexityde_lexical_difficulty` | 0.91 | 0.00 | 0.63 | 0.68, 0.70 | 0.70, 0.67 |
| `textcomplexityde_understandability` | 0.91 | 0.03 | 0.66 | 0.70, 0.72 | 0.73, 0.70 |
| `yadav_full_sentence_difficulty` | 0.96 | 0.32 | 0.68 | 0.69, 0.76 | 0.73, 0.76 |
| `yadav_paced_words_difficulty` | 0.98 | 0.38 | 0.58 | 0.73, 0.79 | 0.74, 0.77 |
| `zhan_remention` | 0.97 | 0.35 | 0.55 | 0.73, 0.77 | 0.60, 0.74 |

The table gives correlations on the development rows of the 13 counted endpoints of the first tier, with the two seeds of each layers arm.

**Token features added nothing measurable once four depths were read.** On the first tier, adding them to the layers arm changes the share by +0.001 [−0.012, +0.013] and −0.016 [−0.027, −0.001]. Adding them to the wide arm changes it by +0.014 [−0.023, +0.045] and +0.028 [−0.001, +0.054]. No tier shows a change that both seeds support. Surprisal and the word's own tokens are computed from the same backbone states, and the reader may already recover what they carry; we did not test that.

**A high correlation can come from position alone.** Several studies showed readers more than one version of the same material, and the versions differ in one place. A forecast can follow the differences between positions, such as a first region against a late one, and still miss what the study changed. For each pair of versions we therefore correlated the forecast difference with the observed difference at matching positions of the development rows.

| Endpoint | Matched positions | Families | Released | Layers, two seeds | Overall correlation of the layers arm |
| --- | ---: | ---: | ---: | ---: | ---: |
| `context_first_readback` | 1,072 | 7 | −0.08 | −0.01, −0.02 | 0.96, 0.95 |
| `first_readback_risk` | 113 | 16 | 0.09 | 0.07, 0.03 | 0.86, 0.87 |
| `frick_first_report` | 59 | 4 | 0.40 | 0.61, 0.65 | 0.55, 0.61 |

The two eye-tracking readback endpoints sit near the limit overall and follow none of the version differences, so their gain comes from the differences between regions. The first report of a contradiction follows part of them. In three of the four Frick stories, 44% to 57% of the readers still at risk reported the contradicting sentence of the changed version. The second seed raised its forecast there to 12% and 28% in two stories and stayed near 2% in the third. The overall correlation of an endpoint is therefore not enough to tell whether a model responds to what the study manipulated. [Version differences](../results/reader-agreement/version-contrasts.json) · [Code](version_contrasts.py)

**Which depth carries the gain is not yet known.** The learned projections at the four depths are of similar size, with Frobenius norms of 9.9, 10.1, 9.4 and 8.8 for the first seed. That shows the reader draws on all four, not which of them matters. Arms that read one depth at a time would answer it.

The states passed the registered prefix check before fitting: the state of an unchanged prefix moved by at most 1.1 × 10⁻⁵ in relative RMS when later text was removed or replaced, and by 1.6 × 10⁻⁵ when the text was padded beside a longer one, against a tolerance of 0.02. Development rows took no part in fitting or in choosing the stopping point. Each layers reader has 541,999 trainable parameters. [Fitting records and the two layers readers](../results/reader-agreement/l4-frozen) · [Paired differences](../results/reader-agreement/scores-colab.json)

## Training low-rank updates inside the backbone

Every arm above keeps the backbone frozen. The adapted arm tests whether that costs anything. It starts from the fitted layers reader of the first seed and trains, together with that reader, rank-8 updates to the attention projections of every layer: 54 projections with 2.4 million parameters. Training ran on a Colab L4 up to its time limit of 80 minutes, which allowed 1.75 passes over the fitting documents, and kept the state with the lowest validation loss. The forecasts come from a new read of every text with the adapted backbone. The table gives the mean attained share per tier on the development rows.

| Arm | Readers agree | Clean mean | Half noise | Mostly noise |
| --- | ---: | ---: | ---: | ---: |
| Layers, first seed (starting point) | 0.729 | 0.644 | 0.469 | 0.305 |
| Adapted | 0.733 | 0.654 | 0.486 | 0.322 |
| Adapted − starting point | +0.004 [−0.002, +0.009] | +0.010 [−0.005, +0.023] | +0.017 [−0.003, +0.036] | +0.017 [−0.022, +0.041] |
| Layers, second seed − first seed | +0.026 [+0.008, +0.036] | +0.007 [−0.098, +0.261] | −0.072 [−0.160, −0.005] | +0.074 [−0.042, +0.151] |

**Adapting the backbone brought no measurable gain in this setting.** On the first tier the adapted arm is 0.004 above its starting point, and the interval includes zero. The two models are nearly the same, so the interval is narrow: on this split the run rules out a first-tier gain of more than about one hundredth. Changing the seed of the frozen reader moves the score several times as much. Across the 13 counted endpoints of the first tier, the correlation changed by less than 0.01 on average and by at most 0.02; between the two seeds of the frozen reader it differs by 0.03 on average and by up to 0.07. The adapted arm still meets the protocol's criterion against the released checkpoint, as its starting point did, at +0.52 [+0.43, +0.64] on the first tier.

**The validation loss improved for half a pass and then got worse.** It fell from 0.9035 to 0.9022 at the first check, after half a pass, and stood at 0.9032, 0.9044 and 0.9040 at the three later checks, the last two above where it started. The kept state is therefore the one after half a pass. For scale, the two seeds of the frozen layers reader differ by 0.0035 in this loss. A loss that turns upward this early is what fitting the training documents too closely would look like. The job did not record the loss on the fitting documents, so that reading is not confirmed.

**Information flow still holds after adaptation.** With the adapted backbone, the state of an unchanged prefix moved by at most 1.1 × 10⁻⁵ in relative RMS when later text was removed or replaced, and by 8.8 × 10⁻⁶ under padding, against a tolerance of 0.02. Training recomputed each layer during the backward pass to fit in memory; on the two documents checked before training, the states computed that way equalled those of the plain forward pass.

With the reader already drawing on four depths, we have no evidence so far that the backbone itself needs to change. The frozen arms need one read of the texts and then five to seven minutes per fit, against 84 minutes for one adapted model. That is a first reason to keep the backbone frozen, and a limited one: it comes from one run with one seed, rank and learning rate. [Fitting record and forecasts](../results/reader-agreement/l4-adapted) · [Paired differences](../results/reader-agreement/scores-adapted.json)

## Training with other sources when a source has little material

The learning curve left several small controlled studies still improving at full material. Sharing one projection among all sources had not helped them, but each of them then had all of its own material. We therefore tested sharing where it should help most, on a source that has little material of its own. For each of the twelve sources with a counted endpoint in the first two tiers, we kept one eighth, one quarter, one half or all of its fitting families and fitted the final-layer reader twice. *Alone* fits only that source's endpoints. *Together* fits every endpoint of the packet, with the other sources at full material. Both keep the step with the lowest validation loss of the target source, so the other sources do not decide when it stops. The design and the rule for reading the result were fixed in the protocol before any fit. [Protocol](protocol.md#training-with-other-sources-when-a-source-has-little-material)

| Mean attained share | 1/8 | 1/4 | 1/2 | All |
| --- | ---: | ---: | ---: | ---: |
| Readers agree, alone | 0.32, 0.33 | 0.49, 0.49 | 0.61, 0.61 | 0.67, 0.66 |
| Readers agree, together | 0.33, 0.34 | 0.47, 0.48 | 0.59, 0.58 | 0.63, 0.63 |
| Clean mean, alone | 0.21, 0.18 | 0.31, 0.29 | 0.49, 0.44 | 0.45, 0.43 |
| Clean mean, together | 0.41, 0.19 | 0.28, 0.19 | 0.48, 0.37 | 0.48, 0.44 |

Columns give the share of the target's fitting families, and each cell the two seeds. The tier means cover 13 and 9 endpoints. Each target's forecasts come from its own pair of fits and are pooled before scoring.

| Together − alone | Readers agree, seed 1729 | Readers agree, seed 2718 | Clean mean, seed 1729 | Clean mean, seed 2718 |
| --- | ---: | ---: | ---: | ---: |
| 1/8 | +0.013 [−0.026, +0.051] | +0.014 [−0.047, +0.062] | +0.203 [+0.058, +0.439] | +0.005 [−0.245, +0.191] |
| 1/4 | −0.023 [−0.065, +0.020] | −0.012 [−0.038, +0.027] | −0.023 [−0.194, +0.300] | −0.103 [−0.281, +0.149] |
| 1/2 | −0.023 [−0.054, +0.024] | −0.031 [−0.049, +0.010] | −0.017 [−0.117, +0.123] | −0.078 [−0.323, +0.032] |
| All | −0.038 [−0.059, −0.015] | −0.030 [−0.060, −0.010] | +0.024 [−0.091, +0.156] | +0.011 [−0.217, +0.100] |

**Training with other sources did not help a source with little material.** At one eighth of the material, the first-tier difference is +0.01 for both seeds, and both intervals include zero. By the rule fixed in advance, the comparison gives no evidence for the help. At one quarter the difference is slightly negative for both seeds. The comparison had room to show a gain: fitted alone, the first tier rises from 0.32 at one eighth to 0.67 with all material, so the small shares do leave the targets short of material. On the clean-mean tier the first seed gains +0.20 at one eighth and the second gains nothing, so no tier shows the help for both seeds.

**With all material, training together is worse on the first tier.** Both intervals lie below zero. Fitted together at full material, the reader is close to the wide arm of the earlier sections, which also fits every endpoint on one projection, at 0.63. Fitted alone, it is close to the arm with a separate projection per source, at 0.67. That arm's gain of +0.03 on this split was not confirmed by cross-fitting, so we do not read this difference as a general cost of sharing.

**Which targets gain follows what they measure, not how little material they have.** The table gives the attained share on the 13 counted endpoints of the first tier.

| Endpoint | Families of its source kept at 1/8 | Alone at 1/8 | Together − alone at 1/8 | Together − alone with all |
| --- | ---: | ---: | ---: | ---: |
| `ambistory_joint` | 30 of 233 | 0.25 | −0.15, −0.10 | −0.07, −0.06 |
| `blott_2021_sentence_end_sense` | 9 of 60 | 0.49 | −0.43, −0.08 | −0.08, −0.06 |
| `context_first_readback` | 4 of 25 | 0.97 | −0.03, −0.02 | −0.04, −0.06 |
| `cwi_native_marked` | 3 of 23 | 0.31 | +0.08, +0.09 | −0.10, −0.10 |
| `cwi_nonnative_marked` | 3 of 23 | 0.32 | +0.05, +0.07 | −0.08, −0.05 |
| `first_readback_risk` | 9 of 52 | 0.73 | +0.07, +0.04 | −0.01, −0.02 |
| `frick_first_report` | 2 of 10 | 0.36 | −0.19, −0.08 | −0.05, −0.08 |
| `textcomplexityde_complexity` | 2 of 15 | 0.25 | +0.07, +0.16 | −0.02, +0.03 |
| `textcomplexityde_lexical_difficulty` | 2 of 15 | 0.17 | +0.16, +0.18 | −0.03, +0.03 |
| `textcomplexityde_understandability` | 2 of 15 | 0.16 | +0.21, +0.11 | −0.03, +0.03 |
| `yadav_full_sentence_difficulty` | 3 of 17 | −0.01 | +0.17, −0.05 | +0.04, +0.02 |
| `yadav_paced_words_difficulty` | 3 of 17 | −0.06 | +0.11, −0.07 | −0.01, 0.00 |
| `zhan_remention` | 3 of 23 | 0.27 | +0.05, −0.07 | −0.02, −0.06 |

The "alone" column is the mean of the two seeds; the differences give both seeds.

At one eighth, both seeds gain on marking a hard word (CWI), on the three German sentence ratings and on the first backward movement of the eyes. Several other sources in the packet also collect ratings of difficulty or ease, among them CompLex, CLEAR and PLABA. Both seeds lose on judgments of whether text fits: whether a sentence ending makes sense (Blott), whether a story fits a sense of a word (AmbiStory), and the first report of a contradiction (Frick). The amount of material does not separate the two groups. CWI gains with 3 of its 23 families, and Frick loses with 2 of 10. By one quarter these gains have shrunk to a few hundredths, and with all material CWI loses 0.05 to 0.10. The losses on judgments of fit persist: Blott and AmbiStory lose at every share for both seeds, AmbiStory by as little as 0.01, and Frick at seven of the eight.

We read this as two effects that pull against each other; the reading is not yet tested. Other sources supply a general sense of difficulty, which helps a response tied to difficulty while its own material is very small. Sharing 64 values among all 62 endpoints of the packet also costs every target some of its own fit, most where the target needs something the other sources do not. If this is right, giving the target a few values of its own beside the shared vector, or fitting together first and then continuing on the target alone, should keep the gains on difficulty and remove the losses on judgments of fit. Neither has been run; the next section tests what limits sharing in another way. [Fitting records](../results/reader-agreement/small-data/fits.json) · [Scores and paired differences](../results/reader-agreement/small-data) · [Code](small_data.py)

## What limits sharing, and a projection learned without responses

The comparison above left two questions. Why does sharing cost a source with all of its material, and could a source with little material use a projection learned from text alone, so that it fits only its own heads? We tested both with six fits per target, share and seed, at one eighth and at all material. Four fits learn the projection from responses: alone, together, together with a shared vector of 128 values, and together with the target carrying half of the training loss. Two fix the projection before seeing any response and train only the target's heads. *Whitened* keeps the 64 leading principal directions of the final-layer state at unit variance. *Predictive* trains a linear map with the loss of LeJEPA: the map at one reading stop must predict the map at a later stop of the same text, and SIGReg keeps its values spread like a standard normal distribution. Both are learned from the other sources' fitting texts, never from the target's. All fits check the validation loss every 25 steps. The design and the reading rule were fixed in the protocol before any fit. [Protocol](protocol.md#what-limits-sharing-and-a-projection-learned-without-responses)

| Mean attained share | Alone | Together | Together, 128 values | Together, half the loss | Whitened | Predictive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Readers agree, 1/8 | 0.26, 0.25 | 0.30, 0.24 | 0.29, 0.29 | 0.27, 0.27 | 0.19, 0.21 | 0.18, 0.17 |
| Readers agree, all | 0.66, 0.67 | 0.62, 0.64 | 0.65, 0.65 | 0.66, 0.67 | 0.44, 0.45 | 0.44, 0.43 |
| Clean mean, 1/8 | 0.16, 0.23 | 0.43, 0.19 | 0.31, 0.24 | 0.24, 0.09 | 0.24, 0.19 | 0.33, 0.41 |
| Clean mean, all | 0.39, 0.42 | 0.42, 0.46 | 0.47, 0.52 | 0.49, 0.47 | 0.39, 0.42 | 0.42, 0.49 |

Each cell gives the two seeds; the rows give the tier and the share of the target's fitting families.

| Paired difference, readers agree | 1/8, seed 1729 | 1/8, seed 2718 | All, seed 1729 | All, seed 2718 |
| --- | ---: | ---: | ---: | ---: |
| Together − alone | +0.036 [−0.025, +0.091] | −0.004 [−0.069, +0.042] | −0.043 [−0.061, −0.025] | −0.028 [−0.053, −0.006] |
| Together, 128 values − together | −0.011 [−0.050, +0.044] | +0.051 [−0.087, +0.146] | +0.030 [+0.017, +0.040] | +0.007 [−0.011, +0.024] |
| Together, half the loss − together | −0.033 [−0.072, +0.020] | +0.031 [−0.031, +0.092] | +0.042 [+0.026, +0.056] | +0.029 [+0.012, +0.052] |
| Whitened − alone | −0.069 [−0.155, −0.004] | −0.036 [−0.140, +0.020] | −0.220 [−0.283, −0.192] | −0.222 [−0.287, −0.193] |
| Predictive − alone | −0.085 [−0.195, +0.010] | −0.076 [−0.164, −0.009] | −0.226 [−0.262, −0.181] | −0.242 [−0.289, −0.193] |
| Predictive − whitened | −0.016 [−0.072, +0.083] | −0.040 [−0.094, +0.041] | −0.006 [−0.049, +0.078] | −0.020 [−0.078, +0.063] |

**With all material, the cost of sharing comes from the target's small part of the loss.** Fitted together, the target carries one of 24 equal parts of the loss, and the first tier is again below alone for both seeds. Giving the target half of the loss raises it by +0.042 and +0.029 over the plain together fit, with both intervals above zero, so by the rule fixed in advance this is what limits sharing. It brings sharing back to the level of fitting alone, and no further. A comparison we had not fixed in advance puts *together with half the loss − alone* at −0.001 [−0.017, +0.010] and +0.001 [−0.022, +0.023] on the first tier. On the clean-mean tier the same comparison is +0.109 [+0.022, +0.156] and +0.051 [+0.006, +0.089]. That hint deserves a test of its own, not a claim. [Comparison not fixed in advance](../results/reader-agreement/shared-space)

**A wider shared vector did not help for both seeds.** With all material, 128 values gain +0.030 over 64 for the first seed and +0.007 for the second, whose interval includes zero. Width may account for a small part of the cost, but the rule does not support it. That fits the earlier measurement, in which the together fit used at most about 18 equivalent directions of its 64.

**At one eighth of the material no fit helped, and the stopping rule mattered more than any fit.** No difference at one eighth has an interval above zero for both seeds. The alone fits also scored lower than in the previous section, 0.26 and 0.25 against 0.32 and 0.33. The only changes were checks every 25 steps instead of every 100 and the higher step limit. For the first readback study the attained share fell from 0.73 to 0.27. There the alone fit of the first seed kept step 25 and stopped at step 1,025, because no later check was lower within 1,000 steps. Checked every 100 steps, the same fit had run on to step 3,900 and reached a lower validation loss, 0.3625 against 0.3965. In 19 of the 48 alone fits the kept step was 100 or earlier. All six fits share the rule, so their comparison stays fair, but the shift is larger than most of the differences tested. A conclusion about sources with little material should not rest on one stopping rule.

**A projection learned without responses loses much of what the responses need.** With all material, both fixed projections reach about 0.44 on the first tier against 0.66 for alone, and both differences lie far below zero. At one eighth they are also below alone, so by the rule they give no evidence of help. The predictive loss adds nothing measurable to whitening on the first tier: *predictive − whitened* includes zero at both shares for both seeds. Its values were spread much as SIGReg intends, with a variance of 0.97 to 1.00 and 40 to 45 equivalent directions of 64 on held-out texts. On the clean-mean tier the predictive projection lies above alone at one eighth, by +0.17 and +0.18, but both intervals include zero.

| Endpoint | 1/8: alone | 1/8: together, half the loss | 1/8: whitened | 1/8: predictive | All: alone | All: whitened | All: predictive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ambistory_joint` | 0.26 | 0.21 | 0.01 | −0.01 | 0.33 | 0.11 | 0.14 |
| `blott_2021_sentence_end_sense` | 0.35 | 0.30 | 0.31 | 0.41 | 0.48 | 0.39 | 0.43 |
| `context_first_readback` | 0.97 | 0.98 | 0.70 | 0.62 | 0.99 | 0.70 | 0.70 |
| `cwi_native_marked` | 0.30 | 0.33 | 0.24 | 0.12 | 0.69 | 0.32 | 0.22 |
| `cwi_nonnative_marked` | 0.31 | 0.32 | 0.24 | 0.12 | 0.64 | 0.33 | 0.19 |
| `first_readback_risk` | 0.27 | 0.77 | 0.64 | 0.64 | 0.80 | 0.71 | 0.71 |
| `frick_first_report` | 0.33 | 0.33 | 0.07 | 0.17 | 0.54 | 0.04 | 0.15 |
| `textcomplexityde_complexity` | 0.09 | 0.10 | 0.00 | −0.05 | 0.75 | 0.57 | 0.66 |
| `textcomplexityde_lexical_difficulty` | −0.04 | −0.09 | −0.20 | 0.04 | 0.71 | 0.48 | 0.60 |
| `textcomplexityde_understandability` | 0.05 | −0.01 | −0.05 | 0.06 | 0.72 | 0.47 | 0.64 |
| `yadav_full_sentence_difficulty` | 0.07 | 0.01 | 0.13 | −0.01 | 0.72 | 0.61 | 0.43 |
| `yadav_paced_words_difficulty` | 0.00 | −0.05 | 0.12 | −0.02 | 0.66 | 0.61 | 0.34 |
| `zhan_remention` | 0.36 | 0.29 | 0.40 | 0.19 | 0.61 | 0.43 | 0.39 |

The table gives the attained share on the 13 counted endpoints of the first tier, as the mean of the two seeds.

The largest losses with all material are on the first report of a contradiction in Frick, from 0.54 to 0.04 and 0.15; on marking a hard word in CWI, from 0.64 and 0.69 to between 0.19 and 0.33; on judging whether a story fits a sense of a word (AmbiStory), from 0.33 to 0.11 and 0.14; and on the first backward movement in the context study, from 0.99 to 0.70. The 64 leading principal directions hold 55% of the state's variance, yet heads on them do far worse than heads on a learned map of the same width. Much of what these responses need therefore lies outside those directions, in directions of smaller variance that a compression chosen without responses discards. The predictive map keeps what helps to predict later text, and that misses it as well. This reading rests on these two projections at one width of 64 values. A standardisation that keeps the full width of the state was not tested.

Together, the two sets of results say that the projection learned from responses does work that neither the other sources nor the text alone can do for a target. On the first tier, sharing gives a source at most what it gets alone, once it carries enough of the loss. [Fitting records](../results/reader-agreement/shared-space/fits.json) · [Fixed projections](../results/reader-agreement/shared-space/projections.json) · [Scores and paired differences](../results/reader-agreement/shared-space) · [Code](shared_space.py)

## Four depths: cross-fitting and sharing

Two earlier results rested on less than the reader we release: the gain of reading four depths had only the fixed split behind it, and the comparisons of sharing used the final layer. We repeated both on four depths. One Colab L4 job read every text once through the frozen FP32 backbone and stored the states at depths 6, 12, 18 and 24 at every reading stop, in bfloat16 as the L4 fits held them; it fitted nothing. Against the final-layer states archived earlier, its depth-24 states differ by about 0.0016 in relative RMS. The design and the reading rule were fixed in the protocol before any fit. [Protocol](protocol.md#four-depths-cross-fitting-and-sharing)

**Cross-fitting confirms the gain of reading four depths.** With the five folds of the final-layer cross-fit, the layers arm attains 0.74 and 0.73 on the first tier, against 0.635 and 0.631 for the wide arm of the same seed, over 14 endpoints.

| Layers − wide, cross-fitted | Readers agree | Clean mean | Half noise | Mostly noise |
| --- | ---: | ---: | ---: | ---: |
| Seed 1729 | +0.105 [+0.077, +0.133] | +0.052 [−0.025, +0.137] | +0.059 [+0.003, +0.124] | +0.017 [−0.034, +0.068] |
| Seed 2718 | +0.103 [+0.074, +0.129] | +0.088 [+0.024, +0.152] | +0.028 [−0.032, +0.098] | +0.068 [+0.013, +0.135] |

The tier means cover 14, 13, 8 and 17 endpoints. Both first-tier intervals lie above zero, so by the rule the gain is confirmed. It is the size the fixed split showed (+0.094 and +0.117), while the gain of separate sources, +0.03 on the fixed split, had shrunk to +0.014 under cross-fitting. On the clean-mean tier the cross-fitted gain is smaller than on the fixed split, and only the second seed's interval lies above zero. [Cross-fitted scores](../results/reader-agreement/four-depths)

**On four depths, sharing again neither helps a source with little material nor limits one with all of it.** The same twelve targets, two shares, three fits and stopping rule as in the previous section; seed 1729 ran on the laptop and seed 2718 on a second L4 job, as the amendment fixed.

| Mean attained share | Alone | Together | Together, half the loss |
| --- | ---: | ---: | ---: |
| Readers agree, 1/8 | 0.54, 0.52 | 0.56, 0.54 | 0.55, 0.55 |
| Readers agree, all | 0.75, 0.74 | 0.74, 0.75 | 0.75, 0.74 |
| Clean mean, 1/8 | 0.35, 0.29 | 0.39, 0.47 | 0.35, 0.44 |
| Clean mean, all | 0.45, 0.48 | 0.64, 0.65 | 0.46, 0.57 |

| Paired difference | Readers agree, 1/8 | Readers agree, all | Clean mean, all |
| --- | ---: | ---: | ---: |
| Together − alone, seed 1729 | +0.029 [−0.001, +0.066] | −0.018 [−0.034, −0.000] | +0.182 [+0.035, +0.252] |
| Together − alone, seed 2718 | +0.027 [−0.022, +0.058] | +0.012 [−0.010, +0.031] | +0.163 [+0.073, +0.277] |
| Half the loss − together, seed 1729 | −0.018 [−0.036, +0.009] | +0.015 [−0.007, +0.036] | −0.177 [−0.294, +0.026] |
| Half the loss − together, seed 2718 | +0.006 [−0.020, +0.038] | −0.010 [−0.026, +0.010] | −0.081 [−0.252, +0.030] |
| Half the loss − alone, seed 1729 | +0.011 [−0.001, +0.036] | −0.004 [−0.014, +0.013] | +0.005 [−0.122, +0.166] |
| Half the loss − alone, seed 2718 | +0.033 [−0.004, +0.053] | +0.002 [−0.013, +0.020] | +0.083 [−0.015, +0.223] |

At one eighth, together − alone is about +0.03 for both seeds, but both intervals include zero, so by the rule there is no evidence for the help; on the final layer, under the same stopping rule, it was +0.036 and −0.004. With all material, half the loss − together is +0.015 and −0.010, with both intervals including zero, so the rule no longer finds that the target's small part of the loss limits sharing; on the final layer it was +0.042 and +0.029, both above zero. The reason is visible in the first comparison: on four depths, training together with all material costs the first tier −0.018 for one seed and nothing for the other, against −0.043 and −0.028 on the final layer. With less cost to recover, giving the target more of the loss has nothing left to recover.

**Four depths do more for a source with little material than sharing does.** Fitted alone at one eighth, the first tier reaches 0.54 and 0.52 on four depths against 0.26 and 0.25 on the final layer under the same stopping rule, and with all material 0.75 and 0.74 against 0.66 and 0.67. Across both shares, 13 of the 48 alone fits kept step 100 or earlier, against 19 of 48 on the final layer, so early stopping still occurs but less often. The gain from four depths at one eighth is about ten times the largest gain from sharing at the same share.

**On the clean-mean tier, training together helps with all material for both seeds.** Together − alone is +0.18 and +0.16, both intervals above zero, and giving the target half the loss takes most of that back. The tier pools nine endpoints of mixed sources, and the rule fixed in advance reads only the first tier, so we report this as a finding to test, not as a result about sharing in general. Its pattern fits the reading below: a noisier endpoint gains from the general sense of difficulty other sources supply, and loses it when its own share of the loss grows.

| Endpoint | 1/8: alone | 1/8: together − alone | All: alone | All: together − alone | All: half the loss − together |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ambistory_joint` | 0.39 | −0.04, +0.04 | 0.47 | −0.01, +0.01 | +0.02, 0.00 |
| `blott_2021_sentence_end_sense` | 0.55 | −0.03, +0.04 | 0.66 | +0.02, −0.05 | −0.02, +0.04 |
| `context_first_readback` | 0.98 | −0.03, −0.02 | 0.98 | −0.04, −0.02 | +0.02, 0.00 |
| `cwi_native_marked` | 0.60 | +0.02, −0.01 | 0.81 | −0.07, −0.04 | +0.07, +0.05 |
| `cwi_nonnative_marked` | 0.64 | −0.04, −0.02 | 0.78 | −0.03, −0.03 | +0.05, +0.04 |
| `first_readback_risk` | 0.81 | +0.01, +0.01 | 0.86 | −0.02, +0.03 | +0.05, +0.01 |
| `frick_first_report` | 0.19 | −0.05, +0.01 | 0.64 | −0.14, +0.06 | +0.06, −0.05 |
| `textcomplexityde_complexity` | 0.61 | +0.05, +0.11 | 0.76 | +0.03, +0.02 | −0.01, −0.04 |
| `textcomplexityde_lexical_difficulty` | 0.47 | +0.06, +0.15 | 0.73 | +0.05, +0.02 | −0.04, −0.03 |
| `textcomplexityde_understandability` | 0.53 | +0.05, 0.00 | 0.76 | +0.03, +0.01 | −0.03, −0.02 |
| `yadav_full_sentence_difficulty` | 0.40 | +0.12, +0.09 | 0.76 | −0.02, +0.03 | +0.01, −0.04 |
| `yadav_paced_words_difficulty` | 0.36 | +0.10, +0.05 | 0.78 | −0.01, 0.00 | 0.00, −0.04 |
| `zhan_remention` | 0.30 | +0.15, −0.10 | 0.71 | −0.03, +0.12 | +0.02, −0.05 |

The table gives the attained share on the 13 counted endpoints of the first tier. "Alone" columns are the mean of the two seeds; the differences give both seeds.

**The split by what the endpoint measures holds in part.** At one eighth, both seeds still gain on the German sentence ratings (TextComplexityDE) and on Yadav's two difficulty ratings, as on the final layer. Marking a hard word in CWI no longer gains, because fitted alone on four depths it already reaches 0.60 to 0.64 with three families. The losses on judgments of fit are no longer shared by both seeds: Blott, AmbiStory and Frick lose for the first seed and gain or hold for the second. With all material, CWI is the one source that loses with training together for both seeds and gains back with half the loss for both. Differences by endpoint rest on four to nine development families each and move by several hundredths between seeds, so only signs shared by both seeds are read here.

The two lines together say that, for this reader, the depth of the input matters far more than which other sources it trains with. The one result of the previous section that sharing seemed to need fixing, the target's small part of the loss, mostly disappears when the reader reads four depths. The released reader trains all sources together on four depths, and on the first tier that costs it at most about 0.02 against fitting each source alone. The fits took 4.1 and 4.3 hours per seed. [Scores and paired differences](../results/reader-agreement/four-depths) · [Code](shared_space.py) · [States and fits on Colab](train_l4.py)

## Reading a short window of recent words

People take in a few words at once and look back at recent ones. The reader so far forecasts from the backbone's state at one stop. We gave it the states at the ends of the four or eight words before each stop, pooled by learned weights and added to the stop's projected vector through a map that starts at zero. Nothing after the stop is read. One L4 job read every text once, at 442,170 places. The states passed the prefix check (1.1 × 10⁻⁵ after later text changed, 1.6 × 10⁻⁵ after padding). The job then fitted the three arms with two seeds each. The refitted layers readers stopped at the same steps and validation losses as in the job of 27 November. The design and the reading rule were fixed in the protocol before any fit. [Protocol](protocol.md#reading-a-short-window-of-recent-words)

| Mean attained share | Layers | Window 4 | Window 8 |
| --- | ---: | ---: | ---: |
| Readers agree | 0.729, 0.755 | 0.754, 0.754 | 0.717, 0.748 |
| Clean mean | 0.644, 0.651 | 0.625, 0.652 | 0.600, 0.642 |

| Paired difference | Readers agree, seed 1729 | Readers agree, seed 2718 | Clean mean, seed 1729 | Clean mean, seed 2718 |
| --- | ---: | ---: | ---: | ---: |
| Window 4 − layers | +0.025 [−0.017, +0.047] | −0.000 [−0.033, +0.032] | −0.019 [−0.098, +0.100] | +0.001 [−0.094, +0.112] |
| Window 8 − window 4 | −0.037 [−0.047, −0.013] | −0.007 [−0.026, +0.013] | −0.025 [−0.096, +0.039] | −0.010 [−0.080, +0.054] |
| Window 8 − layers | −0.012 [−0.042, +0.012] | −0.007 [−0.039, +0.021] | −0.043 [−0.127, +0.071] | −0.009 [−0.104, +0.077] |

**The window did not help.** On the first tier, *window 4 − layers* is +0.025 and 0.000, and both intervals include zero, so by the rule there is no evidence for the help. Eight words are worse than four for the first seed, with the interval below zero, and no better for the second. The validation losses agree: 0.9186 and 0.9214 for window 4 against 0.9035 and 0.9000 for the layers readers. Every window fit also stopped earlier, keeping step 300 to 900 against 1,100 and 1,700. The extra parameters are few (a 64 × 64 map and a dozen values). The earlier stop therefore suggests that the window lets the reader fit the fitting rows faster, not that it carries more of what generalises. This reading is not tested.

**The reader did not use order within the window.** The learned pooling is almost even: its entropy is 0.995 of an even spread for every fit, and the distance values stay within ±0.15 of zero. The map itself grew, to a Frobenius norm of 3.0 to 3.9, so the pooled vector did enter the forecasts. What it added was roughly the mean of the recent words' projected states.

| Endpoint | Layers | Window 4 − layers | Window 8 − layers |
| --- | ---: | ---: | ---: |
| `ambistory_joint` | 0.46 | +0.04, +0.00 | +0.03, +0.02 |
| `blott_2021_sentence_end_sense` | 0.65 | +0.03, +0.08 | −0.02, +0.04 |
| `context_first_readback` | 0.96 | −0.04, −0.02 | −0.10, −0.02 |
| `cwi_native_marked` | 0.75 | −0.02, −0.04 | −0.07, −0.06 |
| `cwi_nonnative_marked` | 0.74 | −0.01, −0.06 | −0.04, −0.06 |
| `first_readback_risk` | 0.88 | −0.08, −0.04 | −0.12, −0.03 |
| `frick_first_report` | 0.60 | +0.10, +0.01 | −0.10, −0.03 |
| `textcomplexityde_complexity` | 0.77 | −0.01, −0.02 | 0.00, −0.02 |
| `textcomplexityde_lexical_difficulty` | 0.76 | −0.01, −0.02 | +0.01, −0.01 |
| `textcomplexityde_understandability` | 0.78 | −0.01, −0.01 | −0.01, −0.04 |
| `yadav_full_sentence_difficulty` | 0.75 | +0.18, +0.11 | +0.13, +0.12 |
| `yadav_paced_words_difficulty` | 0.77 | +0.15, +0.09 | +0.10, +0.10 |
| `zhan_remention` | 0.78 | +0.04, −0.09 | +0.05, −0.10 |

The table gives the attained share on the 13 counted endpoints of the first tier. "Layers" is the mean of the two seeds; the differences give both seeds.

**The prediction was partly wrong.** We expected any gain on responses that combine recent words, among them the first move back in self-paced reading. Both readback endpoints lose instead, for both seeds and both widths, and so does marking a hard word in CWI. Both seeds gain on Blott's judgment of fit and on Yadav's two difficulty ratings, by +0.09 to +0.18. Yadav's ratings follow a sentence; a pooled view of its last words may add to the state at its end. With 17 families in the source and four to nine on the development rows, that gain needs the cross-fit before it counts.

**The forecasts follow the manipulated differences more closely.** This comparison is reported alongside the rule, not part of it. At matching positions of paired versions (see "A high correlation can come from position alone"), window 4 raises the correlation of forecast and observed differences in Frick from 0.61 and 0.65 to 0.77 and 0.77. In the context readback study it rises from −0.01 and −0.02 to 0.15 and 0.16, while that endpoint's overall share falls slightly. Both rest on few families, 4 and 7, and carry no interval. Still, the window changes how the reader responds to what the study changed, more than its overall score shows. A test of the version differences with family intervals would settle whether that holds.

Taken together: a pooled look at recent words does not raise the score by the rule fixed in advance, and the reader ignores order inside it. The effect on manipulated differences is the one sign that the window adds something beyond the stop's own state. [Scores and paired differences](../results/reader-agreement/window) · [Code](window.py)

## The released reader on the formal holdouts

The four sealed assays were scored once with the released reader, by the unchanged scoring functions of their notes. The readouts read the reader's 64-value shared vector where the notes read the earlier fit's state; everything else, including the rule for each assay, is the note's. All states were computed on the laptop, and cutting a text after a stop changed the stop's states by at most 6 × 10⁻⁶ in relative RMS over 44 sampled stops. Forecasts were sealed before any holdout response was loaded. [Protocol](protocol.md#formal-holdouts-with-the-released-reader) · [Forecasts and scores](../results/reader-agreement/holdouts) · [Code](holdouts.py)

**Where the effect falls, the reader mostly agrees with readers; how large it is, it misses.** On the two syntactic-ambiguity assays the forecast differences between the ambiguous and the control version point the way readers' do at most positions, but they are one to two orders of magnitude smaller.

| SAP self-paced reading | Readers, log time [95% interval] | Forecast | Direction |
| --- | ---: | ---: | --- |
| MV/RR, disambiguating word | +0.052 [+0.028, +0.078] | −0.037 | opposite |
| MV/RR, next word | +0.253 [+0.228, +0.280] | +0.016 | same |
| MV/RR, second word after | +0.167 [+0.142, +0.192] | −0.001 | opposite |
| NP/S, disambiguating word | +0.051 [+0.032, +0.073] | +0.011 | same |
| NP/S, next word | +0.086 [+0.059, +0.113] | +0.019 | same |
| NP/S, second word after | +0.036 [+0.014, +0.056] | +0.005 | same |
| NP/Z, disambiguating word | +0.129 [+0.110, +0.148] | −0.011 | opposite |
| NP/Z, next word | +0.187 [+0.160, +0.214] | +0.033 | same |
| NP/Z, second word after | +0.082 [+0.063, +0.100] | +0.013 | same |

The direction agrees at one of three disambiguating words and at six of nine positions. Each value is the ambiguous minus the control version, averaged over 24 item pairs (23 for NP/Z, second word after). The ridge readout fitted on the Paape and Vasishth positions correlates 0.75 with their observed log times in sample. Two of the three opposite directions fall on the disambiguating word itself, where readers slow down less than on the next word.

| Timkey eye movements | Readers [95% interval] | Forecast | Likelihood: reader − word length and position [95% interval] |
| --- | ---: | ---: | ---: |
| Regression out, next word | +19.1 [+16.0, +22.1] points | +0.45 points | −0.004 [−0.011, +0.007] |
| Forward reading time, disambiguating word | +13.8 [+2.6, +23.4] ms | +1.4 ms | +0.024 [+0.009, +0.038] |
| Gaze before a regression, disambiguating word | +48 [+26, +71] ms | +1.8 ms | +0.022 [+0.013, +0.032] |
| Go-past time, next word | +674 [+564, +781] ms | +15 ms | +0.060 [+0.037, +0.083] |

All four forecast effects point the way readers' do, at 2 % to 10 % of their size. The likelihood is the mean negative log likelihood per response, in nats, lower is better; for the three times the reader does worse than word length and position alone, and for regressions it does not differ. On held-out OneStop reading batches the reader's eye-movement readouts beat that baseline on three of the four measures (and tie on gaze before a regression), so what does not carry over is mostly the step from ordinary paragraphs to garden-path sentences.

**Belief updating on Anglin fails.** Three of six comparisons go the published way and none falls within the ±0.5 tolerance, so the assay fails by its rule. Forecast changes are at most 0.06 points on the 1–8 scale, against 0.28 to 1.04 for readers. The readout comes from Rodger's paired policy ratings, which have one development family, and maps a 0–100 slider onto an eight-point scale; the forecast barely moves between the stops. [Scores](../results/reader-agreement/holdouts/scores/anglin.json)

**Comprehension on Traditional Chinese MECO is as good as the base rate.** The reader's forecast of answering correctly gives 0.490 nats per answer against 0.482 for the OneStop base rate, a difference of +0.008 [−0.005, +0.024], which the note reads as undecided. Its mean forecast, 82.8 %, is close to the readers' 81.3 %. The readout is the OneStop first-reading endpoint, which is in the mostly-noise tier and attains −0.06 on development rows, so a forecast near the base rate is what its development score predicts. [Scores](../results/reader-agreement/holdouts/scores/meco.json)

Taken together, the holdouts say the same as the version contrasts on the development rows: the released reader places effects of a manipulation largely where readers show them, but forecasts them far too small. On the two holdouts whose readout rests on a weak endpoint, Anglin and MECO, it adds nothing to a base rate.

## Do the sources share what they learn, and do they agree on difficulty?

Sharing a projection neither helped a source nor, once the source carried enough of the loss, hurt it. Two explanations fit that: the sources measure different things, or they disagree. No document is read by two sources, so their responses cannot be compared on the same text. We fitted every source alone instead and asked two questions of those models, using only fitting and validation rows. Does one source's projection carry what another needs? And does one source's model of difficulty predict what another source's readers found hard? The design and the reading rules were fixed in the protocol before any of these models were fitted. [Protocol](protocol.md#do-the-sources-share-what-they-learn-and-do-they-agree-on-difficulty)

**Another source's projection rarely carries what a target needs.** For each target we froze the projection of every other source and trained only the target's heads. The transfer share compares the target's validation loss with two references. It is 1 when the other projection serves the target as well as the target's own, 0 when it serves it no better than the whitened projection that saw no response, and negative when it serves it worse.

| Target | Own − whitened validation loss | Shared | Partial | Discarded | Not classed | Highest share (from) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AmbiStory | 0.017, 0.019 | 0 | 0 | 18 | 4 | −0.36 (Frick) |
| Blott | −0.011, −0.010 | | | | 22 | — |
| CLEAR | 0.128, 0.139 | 0 | 1 | 18 | 3 | −0.08 (StudentAnnotations) |
| Context readback | 0.033, 0.033 | 0 | 5 | 13 | 4 | +0.03 (first readback) |
| Currie | −0.023, −0.012 | | | | 22 | — |
| CWI | 0.045, 0.047 | 0 | 1 | 17 | 4 | +0.03 (CompLex) |
| First readback | 0.003, 0.004 | 0 | 3 | 15 | 4 | +0.11 (CWI) |
| Frick | 0.119, 0.110 | 0 | 1 | 17 | 4 | +0.13 (context readback) |
| Oliver | 0.007, 0.008 | 1 | 5 | 12 | 4 | +1.25 (TextComplexityDE) |
| TextComplexityDE | 0.109, 0.110 | 0 | 9 | 9 | 4 | +0.41 (PLABA) |
| Yadav | 0.197, 0.191 | 0 | 0 | 18 | 4 | −0.06 (Czech) |
| Zhan | 0.048, 0.051 | 2 | 11 | 5 | 4 | +0.60 (RACE) |

The first column gives, for the two seeds, how much lower the validation loss is with the target's own projection than with the whitened one. *Shared* means a transfer share of at least one half for both seeds, *discarded* below zero for both, *partial* anything between. A pair is not classed when the other source's model kept step 100 or earlier, which Blott, CLEAR and the rereading part of OneStop did for both seeds and Currie for one. The highest share is the mean of the two seeds. Qiao has no validation families and was left out.

In 142 of the 181 classed pairs, another source's projection serves the target worse than whitening does. Each source's 64 values follow its own responses and drop the general directions of the state that whitening keeps. A target therefore gains little from a projection trained for a different response. Partial transfer appears mainly among ratings of difficulty: TextComplexityDE recovers between a fifth and two fifths of what its own projection adds from PLABA, StudentAnnotations and CompLex. Zhan and Oliver show the largest shares, but their own projections beat whitening by only 0.05 and 0.008 in loss, so their shares rest on small differences. For Blott and Currie the whitened projection was better than their own, so no share is defined. Both of their own fits had kept an early step in at least one seed.

**Where sources rate the same kind of difficulty, their readers mostly agree.** We oriented every difficulty and ease rating so that higher means harder, let each source's model forecast its rating on the fitting rows of every other such source, and correlated that forecast with the other source's observed means.

| Pairs of endpoints | Agree | Neither | Conflict |
| --- | ---: | ---: | ---: |
| From different sources | 71 | 73 | 21 |
| Within one source (reference) | 20 | 0 | 0 |

A pair agrees when its interval lies above zero for both seeds and conflicts when it lies below zero for both. Two directions were taken from the observed means within a source: Kerwer's comprehensibility runs opposite to its confusion rating (r = −0.96), and TextComplexityDE's understandability rating runs with its complexity rating (r = 0.86). PLABA's rating of quiz effort was left out because neither rule settled its direction.

The agreement is strongest among the passage and sentence ratings of CLEAR, PLABA, StudentAnnotations and TextComplexityDE, in both directions. It holds across English and German, and across teachers' judgments and readers' ratings of their own reading. Several of these forecasts reach a large part of the limit: TextComplexityDE's lexical difficulty predicts PLABA's overall processing ease at 0.92 and 0.85 of the attainable correlation, PLABA's overall processing ease predicts CLEAR at 0.66, and StudentAnnotations predicts Kerwer's comprehensibility at 0.56 and 0.57. At the level of single words, CWI's marking predicts CompLex's difficulty ratings at 0.59 to 0.67.

**The conflicts run one way.** Of the 21 conflicts, 17 come from the models of Yadav and Kerwer, two studies with few materials: 17 fitting families in Yadav and 30 fitting rows in Kerwer. Where the reverse direction can be computed, it is positive or near zero.

| Forecasting model → observed source | r, two seeds | Reverse direction, r |
| --- | ---: | ---: |
| Yadav, full sentences → CLEAR | −0.12, −0.10 | +0.25, +0.22 |
| Yadav, words at a fixed pace → CLEAR | −0.15, −0.15 | +0.22, +0.20 |
| Yadav, full sentences → PLABA, overall understanding | −0.30, −0.31 | +0.17, +0.10 |
| Yadav, words at a fixed pace → PLABA, overall understanding | −0.31, −0.31 | +0.18, +0.07 |
| Yadav, full sentences → TextComplexityDE, lexical difficulty | −0.16, −0.18 | +0.06, +0.01 |
| Kerwer, comprehensibility → CLEAR | −0.09, −0.10 | +0.39, +0.27 |
| Kerwer, confusion → CLEAR | −0.11, −0.11 | +0.33, +0.20 |
| PLABA, sentence understanding → CWI, non-native | −0.06, −0.06 | −0.07, −0.09 |

If the readers of two studies disagreed about which texts are hard, forecasts would fail in both directions. Here the models of the broader studies predict Yadav's and Kerwer's readers, while the models of Yadav and Kerwer point the wrong way on other texts. We read this as a model of a narrow study learning what marks difficulty within its own materials, and that feature running the other way elsewhere. It is a failure of those models to generalise, not readers contradicting each other. The remaining conflicts set sentence and passage ratings against CWI's marking of single words, at correlations of 0.08 or less. Each head there reads a kind of reading stop it never saw in training. The last row of the table is such a pair, and its reverse direction is negative as well. Kerwer and TextComplexityDE are also negative both ways, from −0.07 to −0.23, though no interval there excludes zero for both seeds. At these sizes we cannot tell a real disagreement from the mismatch of reading stops or from the few materials of Kerwer.

**Taken together**, the sources mostly measure different things, and where they measure the same thing their readers mostly agree. That fits the earlier results. At one eighth of the material, sharing helped CWI and TextComplexityDE, which sit inside the agreeing cluster of difficulty ratings. It cost AmbiStory and Frick, for which the best other projection reached transfer shares of only −0.36 and +0.13, and Blott, for which no share is defined. A target can gain from other sources only where they rate a similar kind of difficulty at a similar level of the text, and even there the gain is partial. [Transfer shares and validation losses](../results/reader-agreement/transfer/transfer.json) · [Agreement on difficulty](../results/reader-agreement/transfer) · [Code](transfer.py)

## Running on Colab

The layers, token-feature and adapted arms need a GPU, to read four depths of the backbone at every stop and to train low-rank updates inside it. The frozen arms finished on the sixth run and the adapted arm on its third request. The failed runs taught four things about the job.

| Attempt | Outcome |
| --- | --- |
| Two requests, three minutes apart | Colab's assignment service returned Service Unavailable. No runtime was assigned. |
| BF16 backbone | Stopped at the prefix check after two minutes. The state of an unchanged prefix moved by up to 0.109 in relative RMS when later text was removed or replaced, and by 0.083 under padding. |
| FP32 backbone, 24,000 tokens per batch | The prefix check passed. Reading ran out of GPU memory in the backbone's reference kernel. |
| FP32 backbone, 6,000 tokens per batch, three runs | The prefix check passed each time. Each runtime was taken back 21 to 23 minutes after it was assigned, before the read had finished. |
| The same job, with a short cell run in the kernel every two minutes | Finished 73 minutes after the runtime was assigned: 27 minutes for the read and 42 for the seven fits. |
| Adaptation, one request | Colab's assignment service returned Service Unavailable. No runtime was assigned. |
| Adaptation, every layer's activations kept for the backward pass | Ran out of GPU memory six minutes after assignment, with 21.4 GiB allocated, even for one document. |
| Adaptation, each layer recomputed during the backward pass | Finished 106 minutes after the runtime was assigned: 84 minutes for training with its validation checks and 20 for the read with the adapted backbone. |

**Information flow holds in FP32 and not in BF16.** The backbone's recurrent layers solve a triangular system within each chunk of the sequence. In exact arithmetic a position depends only on earlier positions. In BF16 the rounding inside a chunk made the state of a prefix depend on what followed it, four orders of magnitude more than in FP32. The job now uses the registered FP32 loader throughout. [Amendment](protocol.md#amendments-before-the-colab-run)

**A detached job loses its runtime after about 22 minutes unless something runs in the kernel.** The driver starts the worker as a separate process and then only downloads files, so the notebook kernel stays idle. Before this change, ten runtimes recorded in this repository's cache were lost between 21.4 and 23.6 minutes after assignment, the three above among them, and one more after about 28 minutes. No detached job kept a runtime longer, and the longest one that finished took 23.6 minutes. With a short cell run every two minutes, the runtime stayed until the job released it at 73 minutes. We take this as Colab reclaiming runtimes whose kernel is idle. That reading rests on these observations and not on a documented rule. The read alone takes 27 minutes at 1,629 tokens per second, so none of the three lost runs could have returned a result. We first blamed another project's session on the same account. That was wrong: one of the three runtimes was lost while no other session was active. [Driver](../backbone_transfer/colab.py)

**Training inside the FP32 backbone fits on the L4 only when layers are recomputed.** The FP32 weights take about 8 GB, and keeping the activations of all 24 layers for the backward pass used up the rest even for a single document. Loading the backbone in BF16 would halve both, but it breaks the prefix property. The job instead recomputes each layer during the backward pass. The library does this only in train mode, so the job first checks that the backbone has no dropout and that its states in train mode equal those of the plain forward pass. Memory in use then stayed near 10.3 of 22.5 GiB, and training ran at 534 to 585 tokens per second. [Amendment](protocol.md#amendments-during-the-colab-runs)

The job is split into a frozen phase and an adaptation phase, halves any batch that does not fit in memory, fits the required arms before the optional ones, and prints its progress, which the kernel cell copies back every two minutes. Over the three runs that held a runtime, the account balance fell by 7.09 compute units: 2.86 for the frozen run, 0.15 for the adaptation run that ran out of memory, and 4.08 for the finished one. No usage reading showed another assignment on the account. The balance is posted with a delay: the reading taken as the frozen run stopped still showed 2.67 used, and one taken 83 seconds later showed 2.86. [Job launcher](colab.py) · [L4 worker](train_l4.py) · [Frozen run record](../results/reader-agreement/l4-frozen/run.json) · [Adaptation run record](../results/reader-agreement/l4-adapted/run.json)

Before each sealing, the whole job ran on a CPU with a small random backbone of the same architecture, including a simulated memory failure. That confirms the code path. It says nothing about the real backbone's scores, speed or memory, which is why two of the failures appeared only on the L4.

## Limits

- **Small development sets.** Most endpoints have four to nine development families, and Kerwer, Rodger and Qiao have too few to count. The first-tier comparison rests on 13 endpoints.
- **Order, not size.** A forecast that orders the units perfectly but predicts differences half as large as the readers' still attains a share of 1. The registered likelihood is the check on calibrated size; we have computed it for the released checkpoint and the two layers readers only.
- **Repeated looks at the development rows.** The refit arms were scored on development rows under the first training settings and again under the chosen ones. Settings were chosen on validation families, and the first-tier score did not move, but the development rows are no longer untouched.
- **A favourable comparison for the released checkpoint.** Its training epoch was chosen on these development rows. The new arms never used them for fitting or selection.
- **One seed for the cross-fitting and the ablation.** The four combinations ran once each, and their regularisation was the better of two settings by validation loss.
- **The layers cross-fit used bfloat16 states.** The four-depth states were stored in bfloat16, as the L4 fits held them, and refitted on the laptop. The cross-fit confirms the gain for both seeds on the first tier; on the clean-mean tier only the second seed's interval lies above zero.
- **One adaptation run.** The adapted arm ran once: one seed, one rank and learning rate, updates to the attention projections only, and 1.75 of the three planned passes. It was scored on the fixed split. Its validation loss was checked every half pass, so a better state between two checks would have been missed. The result says that this setting did not help. It does not say that no change to the backbone can.
- **Sharing on four depths, on the fixed split.** The sharing comparisons were repeated on four depths with two seeds, but on the fixed split only, with one stopping rule and three of the six fits. The wider shared vector and the fixed projections were not repeated there.
- **Small material depends on the stopping rule.** Checking the validation loss every 25 steps instead of every 100 moved the alone fits at one eighth by more than most of the differences tested, because an early low point could end training. The comparisons at one eighth hold under one stopping rule each; a rule that does not hinge on a single early check, such as cross-fitting within the fitting families, was not tried.
- **Fixed projections at one width.** The whitened and predictive projections were tried at 64 values only, with the LeJEPA defaults and a predictor of our choice. The predictive loss was adapted from images to text by predicting a later reading stop; other ways of forming the prediction were not tried.
- **Agreement between sources is read through models.** No text is read by two sources, so agreement on difficulty was measured by letting one source's model forecast another's texts. A low or negative value can come from the model of the first source as well as from its readers, and heads applied to a kind of reading stop they never saw can fail for that reason alone.
- **Formal holdouts.** The released reader was scored once on the four sealed assays, through readouts the scoring notes had fixed for an earlier fit: a ridge on Paape and Vasishth reading times for SAP, OneStop eye-movement readouts for Timkey, Rodger's paired ratings for Anglin and OneStop first-reading accuracy for MECO. The results say how far those readouts carry over, not how well a readout trained on each assay's own kind of response would do.
- **Delegated code.** The reader-keyed script and the script for sources outside the packet were written by separate agents. We reran both end to end. For the first we confirmed that its units reproduce the packet and that its finding matches the corrected estimator. For the second we confirmed that it writes the same file on a rerun and that its one record shared with the packet matches exactly. We did not review either line by line, and for the outside sources the choice of unit and family follows each source note without a second check.

## Reproduce

The local arms need PyTorch with the archived state shards under `.cache/cogllm/union-training/checkpointed`.

```sh
python -m research.reader_agreement.agreement .cache/cogllm/adaptive-joint/inputs/observations \
  --out research/results/reader-agreement/agreement.json
python3 -m research.reader_agreement.reader_keyed
python3 -m research.reader_agreement.outside_packet
python -m research.reader_agreement.local --out .cache/cogllm/reader-agreement/local-pilot --seeds 1729 2718
python -m research.reader_agreement.crossfit --out .cache/cogllm/reader-agreement/crossfit --arm wide-reliability
python -m research.reader_agreement.ablation --out .cache/cogllm/reader-agreement/ablation \
  --input full2048 --shared vector64 --regularisation chosen
python -m research.reader_agreement.colab prepare --output .cache/cogllm/reader-agreement/l4 --phase frozen
python -m research.reader_agreement.colab run "$JOB"
python -m research.reader_agreement.colab prepare --output .cache/cogllm/reader-agreement/l4 --phase adapt \
  --reader "$JOB/extraction/layers-reliability-1729/reader.pt"
python -m research.reader_agreement.colab run "$ADAPT_JOB"
R=research/results
python -m research.reader_agreement.likelihood --packet .cache/cogllm/adaptive-joint/inputs/observations \
  --agreement $R/reader-agreement/agreement.json \
  --forecast released=$R/adaptive-joint-fixed-retention-l4/guarded-fixed-1729/predictions.npz \
  --forecast l4-layers-1729=$R/reader-agreement/l4-frozen/layers-reliability-1729/predictions.npz \
  --forecast l4-layers-2718=$R/reader-agreement/l4-frozen/layers-reliability-2718/predictions.npz \
  --out $R/reader-agreement/likelihood-development.json
python -m research.reader_agreement.version_contrasts --packet .cache/cogllm/adaptive-joint/inputs/observations \
  --forecast released=$R/adaptive-joint-fixed-retention-l4/guarded-fixed-1729/predictions.npz \
  --forecast l4-layers-1729=$R/reader-agreement/l4-frozen/layers-reliability-1729/predictions.npz \
  --forecast l4-layers-2718=$R/reader-agreement/l4-frozen/layers-reliability-2718/predictions.npz \
  --out $R/reader-agreement/version-contrasts.json
for seed in 1729 2718; do for share in 12 25 50 100; do   # sources with little material
  python -m research.reader_agreement.small_data --out .cache/cogllm/reader-agreement/small-data \
    --share $share --seed $seed
done; done
O=.cache/cogllm/reader-agreement/shared-space   # what limits sharing, and fixed projections
for seed in 1729 2718; do python -m research.reader_agreement.shared_space --stage prepare --out $O --seed $seed; done
for fit in alone together together-128 together-half whitened predictive; do for share in 12 100; do
  for seed in 1729 2718; do
    python -m research.reader_agreement.shared_space --stage fit --out $O --fit $fit --share $share --seed $seed
done; done; done
for share in 12 100; do for seed in 1729 2718; do
  python -m research.reader_agreement.shared_space --stage pool --out $O --share $share --seed $seed
done; done
O=.cache/cogllm/reader-agreement/transfer   # what the sources share, and agreement on difficulty
for seed in 1729 2718; do
  python -m research.reader_agreement.transfer --stage donors --out $O --seed $seed
  python -m research.reader_agreement.transfer --stage transfer --out $O --seed $seed
  python -m research.reader_agreement.transfer --stage agree --out $O --seed $seed
done
python -m release.build_reader          # the released reader: seed 2718, chosen by validation loss
python -m release.export_model "$STAGE" && python -m release.verify_reader --release "$STAGE" --backbone "$QWEN_SNAPSHOT"
```

Each wide arm took 127 to 156 seconds and each separate-sources arm about 320 seconds on an Apple M5 Pro. The wide arms have 148,783 trainable parameters and the separate-sources arm 3,164,911. On the L4, the FP32 read of all 2,598,224 tokens took 1,595 seconds and each fit 288 to 422 seconds. For sources with little material, each alone fit took 1 to 22 seconds and each together fit 58 to 237 seconds; the four shares of one seed ran side by side, about 3.5 hours of fitting in all. For the six fits that followed, six to eight processes shared the GPU and the run took 1 hour 46 minutes: each predictive projection trained in 147 to 396 seconds, each fit on a fixed projection took at most 30 seconds, and each together fit 67 to 1,477 seconds. The adaptation took 5,015 seconds, and the read with the adapted backbone 1,201 seconds; the adapted weights (11.8 MB) stay in the job folder, and the run record gives their hash. The scoring commands are in the [protocol](protocol.md#reproduce).
