# Reader agreement as the yardstick for training and evaluation

People who read the same text do not all respond alike, and how much they differ depends on the kind of response. We measure that difference for every registered endpoint, use it to decide how much each endpoint counts during joint training, and judge each forecast against the limit that the readers' own agreement allows. This note fixes the measurement, the scoring rule and the training comparison. We wrote it before any forecast was scored against the limit. [Measurement and scoring code](agreement.py) · [Observation contracts](../union_training/observation-protocol.md)

## Units and scores

The measurement reads the prepared packet of 24 sources and 62 endpoints. A *unit* is one measured item: a text position or version together with the readers who responded to it. One packet row is one unit, with two exceptions. A first-report path contributes one unit per sentence, holding the readers who had not yet reported. A paired before-and-after rating contributes one unit per text, holding every reader who rated it.

Each endpoint has one score per response, chosen so that the unit mean is the quantity a forecast should match.

| Likelihood in the packet | Score of one response |
| --- | --- |
| Grouped continuous value | The reported value |
| Two categories, word marking, or a keyed choice | 1 for the second category, a marked word, or the correct answer; otherwise 0 |
| Ordered rating | The level index |
| More than two unordered categories | One indicator per category; variances and covariances are summed over categories |
| First report | 1 when a reader still at risk first reports at this sentence |
| Paired rating | The rating after reading. The change from the earlier rating is reported as a second score |
| Published coefficient with a standard error | The coefficient, with the squared standard error as its sampling variance |

## Agreement and reliability

For one endpoint, let σ²ᵤ be the variance of the true unit means and σ²ᵣ the variance between readers who saw the same unit. We estimate both by the method of moments for an unbalanced one-way layout, from the count, mean and variance stored for each unit.

- **Agreement** is σ²ᵤ / (σ²ᵤ + σ²ᵣ). It is the share of one reader's response that depends on which unit the reader saw. It runs from 0 to 1, and higher values mean that readers respond alike.
- **Reliability** is the share of the variance of the observed unit means that reflects real differences between units. Unit means count equally, as they do when a forecast is scored. From the variance of the observed unit means we subtract the average sampling variance of a unit mean, and divide the remainder by the variance of the observed unit means. The sampling variance of unit i is the variance between its readers divided by its number of readers nᵢ. A unit with one reader borrows the pooled reader variance. Reliability runs from 0 to 1 and rises with the number of readers.

We also report both quantities after subtracting each material family's mean, so that only differences between positions or versions of the same material count. Intervals are 95% percentile intervals from 2,000 resamples of whole material families.

The packet carries no reader keys, so readers are treated as exchangeable within a unit. A reader who rates every text low then counts as disagreement. Where the same readers rate many units, agreement is therefore a lower bound on how well readers agree about the order of the units. An endpoint whose units mostly carry one response, or one published mean without its spread, has no estimate here.

## Tiers

Tiers use all rows of the packet. They were fixed from the agreement measurement alone.

| Tier | Rule | Role in evaluation |
| --- | --- | --- |
| Readers agree | Agreement ≥ 0.25 and reliability ≥ 0.80 | The model must reproduce these. They decide success. |
| Clean mean | Reliability ≥ 0.75 | Only the group mean is required. Reported beside the first tier. |
| Half noise | Reliability from 0.50 to 0.75 | Kept in training with less weight. Reported, not counted toward success. |
| Mostly noise | Reliability below 0.50 | Kept in training with less weight. Reported, not counted toward success. |
| Unknown | No estimate | Kept in training with the median weight. Reported without a limit. |

## Scoring a forecast

A forecast is scored on development rows only. For each endpoint we compute the Pearson correlation between the forecast unit scores and the observed unit means, over units with equal weight. For an endpoint with several categories, each category is centred separately and the products are summed over categories.

A forecast equal to the true unit means would correlate with the observed means at the square root of the reliability. We call this the *attainable correlation* and estimate it from the same development units. The **attained share** is the correlation divided by the attainable correlation. A value of 1 means the forecast is as good as the readers' sampling noise allows. Sampling can push it above 1 on small development sets. The attained share is undefined when the development reliability is below 0.05.

The same three numbers are reported within material families. Intervals resample development families, with the correlation and the attainable correlation recomputed in each resample.

The headline for a model is the mean attained share over endpoints of the first tier. An endpoint enters a tier mean when its development set has at least four material families and eight units and its attained share is defined. To compare two models we resample families with the same draws for both and report the interval of the difference in the tier mean. Endpoints are treated as fixed in that interval.

The development rows of the released checkpoint were also used to choose its training epoch. New models never use them for fitting or selection, so the comparison is conservative for the new models.

## Training comparison

All arms read the same packet and the same split. Rows with role 0 are for fitting. For each endpoint with at least five fitting families, one fifth of those families, chosen by a hash of the family name, are set aside as validation families to choose the stopping point. Rows with role 1 are scored after training and take no part in fitting or selection.

Every arm keeps each endpoint's registered likelihood and gives each source the same total weight. Arms differ in one factor at a time.

| Arm | Text representation | Endpoint weights | Backbone |
| --- | --- | --- | --- |
| Released | 48 coordinates of the final layer | Equal within source | Frozen |
| Wide, equal | Final layer, full width | Equal within source | Frozen |
| Wide, by reliability | Final layer, full width | By reliability | Frozen |
| Separate sources | Final layer, full width, one projection per source | By reliability | Frozen |
| Layers, by reliability | Four depths, full width | By reliability | Frozen |
| Wide with token features | Final layer, plus the word's tokens and surprisal | By reliability | Frozen |
| Layers with token features | Four depths, plus the word's tokens and surprisal | By reliability | Frozen |
| Adapted | Four depths, full width | By reliability | Low-rank updates to the attention projections |

**Weights by reliability.** Each endpoint's mean loss is multiplied by its reliability estimated on fitting rows, with a floor of 0.1. An endpoint without an estimate takes the median multiplier. Multipliers are rescaled to average 1 within each source, so the source balance is unchanged.

**Representation.** The state at each registered reading stop is layer-normalised and projected to a shared vector of 64 values by one linear map per depth, followed by a tanh. Each endpoint reads that vector through a head with its registered likelihood. The separate-sources arm gives every source its own projection, so no parameter is shared between sources; comparing it with the wide arm shows whether sources help each other. The layers arms read depths 6, 12, 18 and 24 of the 24 layers. The adapted arm starts from the fitted layers arm and then also trains rank-8 updates to the attention projections of every layer.

**Optimisation.** All frozen arms use the same settings: AdamW with learning rate 0.001, weight decay 1 on the projection and 4 on the heads, dropout 0.5 on the input states and 0.6 on the shared vector, 128 rows per endpoint in each step, and a stop when the validation loss has not improved for 1,000 steps. We chose these among twelve settings by validation loss alone, using the archived final-layer states on a laptop. Each arm keeps the step with the lowest validation loss; the separate-sources arm keeps it per source. The adapted arm trains for at most three passes over the fitting documents or 80 minutes and keeps the state with the lowest validation loss.

**Information flow.** Every forecast at a stop may depend only on text up to that stop. After training, each arm must pass the registered prefix check: replacing or removing the text after a stop leaves the state at that stop unchanged within tolerance.

A new arm counts as better than the released checkpoint when its mean attained share over the first tier is higher with an interval for the difference that excludes zero, and its mean over the clean-mean tier is not lower by more than the same interval allows. The formal holdouts (SAP, Anglin and MECO) are not touched in this round.

## Amendments before the Colab run

We changed seven points after the first version of this note. None used a development score to choose between options.

1. **Reliability with equal unit weights.** The first estimator weighted units by their number of readers when it measured the spread between units, but averaged the sampling noise over units equally. A check against raw trials with reader keys showed that this understated reliability where the number of readers varies with the unit mean: first backward movements had 0.81 against a split-half value of 0.96. The estimator above matches the equal weights used in scoring and agrees with the split-half value. The tiers were recomputed. Two endpoints moved, both at a threshold: German sentence understandability rose to the first tier, and one Czech question fell to the last. [Reader-keyed check](reader_keyed.py) · [Split-half values](../results/reader-agreement/reader-keyed.json)
2. **A separate-sources arm.** It tests directly whether sharing a projection across sources helps.
3. **Validation families.** An endpoint with fewer than five fitting families keeps all of them for fitting and follows the overall stopping point.
4. **Pilot.** The released checkpoint and the three final-layer arms were scored on development rows from the archived states before the Colab run, under both versions of the estimator. The Colab run repeats those arms with the fixed settings and adds the layers and adapted arms.

5. **Token features.** Two frozen arms add two things at each stop. The first is the mean final-layer state over the tokens of the word that ends there. The second is five numbers: the word's surprisal under the backbone, the surprisal of its last token, the entropy of the backbone's forecast of the next token, the word's length in characters, and its number of tokens. The numbers are standardised over all stops. Everything comes from the same forward pass and uses only text up to the stop.
6. **FP32 backbone.** The first Colab run loaded the backbone in BF16 and stopped at the prefix check. The state of an unchanged prefix moved by up to 0.109 in relative RMS when the later text was removed or replaced, and by 0.083 when the document was padded beside a longer one. The registered FP32 extraction keeps this below 0.001. The job now uses the registered FP32 loader. The check fails above 0.02.
7. **Arms on Colab.** With the FP32 backbone, the wide and separate-sources arms on Colab would repeat the laptop arms on the same states. The Colab job keeps one wide run as a consistency check and spends its time on the layers, token-feature and adapted arms. The adapted arm reads 2,048 tokens per batch.

## Amendments during the Colab runs

We made two more changes after the frozen arms were scored and before any score of the adapted arm existed. Neither changes what a model computes.

8. **Layers recomputed in the adapted arm.** Keeping every layer's activations for the backward pass exceeded the memory of the L4, even for one document. The adapted arm therefore recomputes each layer during the backward pass. The library does this only in train mode. Before training, the job checks that the backbone has no dropout, that its states in train mode match the plain forward within 10⁻⁴ in relative RMS, and that a gradient reaches the low-rank updates.
9. **A cell in the kernel every two minutes.** The driver starts the worker as a separate process, which leaves the notebook kernel idle, and Colab took back every such runtime after about 22 minutes. The driver now runs a short cell every two minutes, which also copies back the worker's latest progress. [Evidence](results.md#running-on-colab)

## Training with other sources when a source has little material

Fitted on all of their material, sources gained nothing from sharing a projection. The learning curve still rose at full material for several small controlled studies, so sharing may help where a source has too little material of its own. We fixed this comparison on 28 November 2026, before fitting any of its models.

**Sources.** A source is a target when at least one of its primary endpoints in the first two tiers has four or more development families and eight or more units. Twelve sources qualify: AmbiStory, Blott, CLEAR, the context readback study, Currie, CWI, the first readback study, Frick, Oliver, TextComplexityDE, Yadav and Zhan.

**Material.** The validation families of a target stay as they are. Of its remaining fitting families we keep one eighth, one quarter, one half or all, rounded up and never fewer than one. Families are ordered by a hash of their name, so each smaller set lies inside the larger ones, and the endpoints of one source lose the same families.

**Two fits per target and share.** *Alone* fits only the target's endpoints. *Together* fits every endpoint of the packet, with all other sources at their full material. Both read the full-width final-layer states, share one projection among the endpoints they fit, weight endpoints by reliability and use the settings of the frozen arms. Both keep the step with the lowest validation loss of the target source, so the other sources do not decide when the target stops. Each pair runs with seeds 1729 and 2718. No exact text of a target's development rows appears in the fitting rows of another source.

**Scoring.** For each share and seed, the forecasts of every target's endpoints are pooled into one archive per fit and scored on development rows as above. The comparison is the paired difference *together − alone* in mean attained share per tier.

**Reading the result.** Training with other sources helps a source with little material if, at one eighth and at one quarter, the first-tier difference is positive with an interval above zero for both seeds. If the intervals at one eighth include zero for both seeds, the comparison gives no evidence for that help. We report the clean-mean tier and every share alongside.

## What limits sharing, and a projection learned without responses

The comparison above found no help at one eighth and a cost with all material. Two observations on its fits shaped the next step. In refits of three targets, the shared vector of the together fit spread its variance over at most about 18 equivalent directions of its 64 (the participation ratio of the vector's covariance), so width seems not to be what limits it; variance is not information, though, so this does not settle it. And many fits on little material kept the first validation check, at step 100. We ask two questions. What limits sharing: the width of the shared vector, or the small part of the training loss that the target carries? And can a projection learned from text alone, without any responses, let a source with little material fit only its own heads? We fixed this comparison on 28 November 2026, before fitting any of its models.

**Targets, material and seeds.** The twelve targets of the previous section, at one eighth and at all of their fitting families, chosen as there, with seeds 1729 and 2718.

**Checks.** Every fit measures the validation loss every 25 steps and stops after 40 checks without improvement, the same 1,000 steps as before, so a fit on little material can keep a state before step 100. The alone and together fits are rerun with this setting. The results of the previous section stay as they are.

**Step limit, changed after a pilot.** We first ran the six fits for Frick at one eighth with the step limit of the frozen arms, 4,000 steps, and looked only at validation losses. Both fits on a fixed projection were still improving at the limit and kept steps 3,900 and 3,950; with a limit of 20,000 they stopped on their own at 6,700 and 9,075 steps. Every fit therefore runs for at most 20,000 steps. The pilot's fits are not part of the results.

**Six fits per target, share and seed.**

| Fit | Endpoints fitted | Projection |
| --- | --- | --- |
| Alone | The target's | Learned, 64 values |
| Together | All | Learned, 64 values |
| Together, 128 values | All | Learned, 128 values |
| Together, target half the loss | All | Learned, 64 values; the target's endpoints carry half of the training loss and the other sources share the other half |
| Whitened | The target's | Fixed: PCA whitening to 64 values |
| Predictive | The target's | Fixed: learned from text alone with a predictive loss and SIGReg |

All fits weight endpoints by reliability within a source, keep the step with the lowest validation loss of the target and otherwise use the settings of the frozen arms.

**The fixed projections.** Both are learned from the fitting documents of the other sources. Any document read by a row of the target is left out, so the projection has seen none of the target's texts, and no development document enters. They are computed again for each target and seed. The reader then trains only the heads. The fixed vector passes through the same tanh, and input dropout is off: it would only add noise to a map that cannot adapt, and whitening would enlarge that noise in the directions of small variance.

- *Whitened.* The layer-normalised states at all stops of those documents are centred and projected on their 64 leading principal directions, each scaled to unit variance.
- *Predictive.* A linear map from the layer-normalised state to 64 values is trained with the loss of LeJEPA (Balestriero and LeCun, 2025): (1 − λ) times a prediction loss plus λ times SIGReg, with their default λ = 0.05. For the prediction loss, a network with one hidden layer of 256 values and a GELU takes the 64 values at a stop and the logarithm of one plus the number of tokens to a later stop of the same document, and predicts the 64 values at that later stop. The later stop is drawn among the next eight. The loss is the mean squared error, and gradients flow through both stops, with no stop-gradient. SIGReg is the Epps–Pulley statistic on 1,024 random directions drawn anew at each step, integrated by the trapezoidal rule at 17 points on [−5, 5], on 512 stops drawn from all stops of the training documents, including documents with a single stop. Each step also draws 512 pairs of stops. Training uses AdamW with learning rate 0.001 and no weight decay, for at most 20,000 steps. Every 500 steps the same loss is measured, with fixed directions, on a tenth of the training documents chosen by a hash of their identifier and never trained on; the map with the lowest value is kept, and training stops after ten checks without improvement. No response enters this training. The map reads only the state at the stop, so each forecast still depends only on text up to that stop.

**Scoring.** For each share and seed, the forecasts of every target's endpoints are pooled into one archive per fit and scored on development rows as above. The first question compares *together − alone*, *together with 128 values − together* and *together with half the loss − together*. The second compares *whitened − alone*, *predictive − alone* and *predictive − whitened*. Until every fit is done, only validation losses and the loss of the predictive training are looked at; development rows are scored once, after all fits.

**Reading the result.** For the first question we read the first tier with all material. Width limits sharing if *together with 128 values − together* is positive with an interval above zero for both seeds. The target's small part of the loss limits it if *together with half the loss − together* is positive with an interval above zero for both seeds. For the second question we read the first tier at one eighth. A projection learned without responses helps a source with little material if *whitened − alone* or *predictive − alone*, each read on its own, is positive with an interval above zero for both seeds. The predictive loss adds to whitening if *predictive − whitened* is positive with an interval above zero for both seeds. Where the intervals include zero for both seeds, the comparison gives no evidence for the effect. We report the clean-mean tier, the other share and each first-tier endpoint alongside.

## Do the sources share what they learn, and do they agree on difficulty?

Sharing a projection neither helped a source nor, once the source carried enough of the loss, hurt it. That leaves open whether the sources teach each other little because they measure different things, or because they disagree. No document is read by two sources, so their responses cannot be compared on the same text. We use fitted models instead, and look only at fitting and validation rows: no development row is scored. We fixed this analysis on 28 November 2026, before fitting any of its models.

**Models of each source alone.** Every source is fitted alone on all of its fitting families, with the settings of the previous section and seeds 1729 and 2718. A source without validation families has no stopping point of its own and is left out. These models see no text or response of any other source.

**Does one source's projection carry what another needs?** For each of the twelve targets B and each other source A, we freeze the projection of A's model and train only B's heads, as for the fixed projections of the previous section. Two references use the same procedure on B: B's own projection, and the whitened projection, which saw no response. We compare the validation loss of B, weighted as in training, through the transfer share (whitened − A) / (whitened − own). It is 1 when A's projection serves B as well as B's own, 0 when it serves B no better than a projection learned without responses, and negative when A's training discarded what a projection without responses keeps. A projection kept at step 100 or earlier has barely moved from its starting point; such a donor is reported but not classed. We call a pair *shared* when the share is at least one half for both seeds, *discarded* when it is below zero for both seeds, and otherwise *partial*. A target whose own projection is not better than the whitened one on validation loss for a seed has no defined share for that seed.

**Do the sources agree on what is hard?** Several sources rate difficulty or ease: CompLex, CWI, CLEAR, Kerwer, PLABA, StudentAnnotations, TextComplexityDE and Yadav. We orient every such endpoint so that higher means harder, from each source's documentation. Where the documentation does not settle the direction, we take it from the sign of the correlation between that endpoint's observed means and those of another endpoint of the same source whose direction is documented, on the same fitting rows. The model of source A then forecasts its own difficulty endpoint on the fitting rows of another source B, at B's reading stops. A head that reads one stop uses the first stop of B's row; a head that reads a target and the document end is applied only where B's rows have both. We correlate A's oriented forecast with B's oriented observed means, unit by unit, and divide by the correlation that B's reader agreement allows, with an interval from resampling B's families, as in scoring. Two endpoints *agree* when the interval lies above zero for both seeds and *conflict* when it lies below zero for both seeds. Pairs within one source read the same texts that trained the model, so we report them only as a reference.

**One endpoint left out, after the models were fitted and before any correlation was computed.** PLABA's rating of the effort a quiz took has no documented direction and shares no row with an endpoint of PLABA whose direction is documented, so neither rule settles its direction. We leave it out rather than choose a direction ourselves.

## Reproduce

```sh
python -m research.reader_agreement.agreement .cache/cogllm/adaptive-joint/inputs/observations \
  --out research/results/reader-agreement/agreement.json
python -m research.reader_agreement.score --packet .cache/cogllm/adaptive-joint/inputs/observations \
  --agreement research/results/reader-agreement/agreement.json \
  --forecast released=research/results/adaptive-joint-fixed-retention-l4/guarded-fixed-1729/predictions.npz \
  --out research/results/reader-agreement/released-scores.json
python3 -m research.reader_agreement.reader_keyed
python -m research.reader_agreement.colab prepare --output .cache/cogllm/reader-agreement/l4 --phase frozen
python -m research.reader_agreement.colab run "$JOB"
python -m research.reader_agreement.colab prepare --output .cache/cogllm/reader-agreement/l4 --phase adapt \
  --reader "$JOB/extraction/layers-reliability-1729/reader.pt"
python -m research.reader_agreement.colab run "$ADAPT_JOB"
O=.cache/cogllm/reader-agreement/small-data
for share in 12 25 50 100; do for seed in 1729 2718; do
  python -m research.reader_agreement.score --packet .cache/cogllm/adaptive-joint/inputs/observations \
    --agreement research/results/reader-agreement/agreement.json \
    --forecast alone=$O/share-$share/seed-$seed/alone.npz --forecast together=$O/share-$share/seed-$seed/together.npz \
    --out research/results/reader-agreement/small-data/scores-$share-$seed.json
done; done
O=.cache/cogllm/reader-agreement/shared-space
for share in 12 100; do for seed in 1729 2718; do
  F=$O/share-$share/seed-$seed
  python -m research.reader_agreement.score --packet .cache/cogllm/adaptive-joint/inputs/observations \
    --agreement research/results/reader-agreement/agreement.json \
    --forecast alone=$F/alone.npz --forecast together=$F/together.npz --forecast together-128=$F/together-128.npz \
    --forecast together-half=$F/together-half.npz --forecast whitened=$F/whitened.npz \
    --forecast predictive=$F/predictive.npz \
    --compare together:alone --compare together-128:together --compare together-half:together \
    --compare whitened:alone --compare predictive:alone --compare predictive:whitened \
    --out research/results/reader-agreement/shared-space/scores-$share-$seed.json
  python -m research.reader_agreement.score --packet .cache/cogllm/adaptive-joint/inputs/observations \
    --agreement research/results/reader-agreement/agreement.json \
    --forecast alone=$F/alone.npz --forecast together-half=$F/together-half.npz \
    --out research/results/reader-agreement/shared-space/extra-half-vs-alone-$share-$seed.json   # not fixed in advance
done; done
```
