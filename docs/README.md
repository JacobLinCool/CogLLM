# CogLLM documentation

[Try the public app](https://huggingface.co/spaces/JacobLinCool/CogLLM) or [read how closely the released reader follows human readers](../research/reader_agreement/results.md).

## Start with the app

- [CogLLM Reader](https://huggingface.co/spaces/JacobLinCool/CogLLM) estimates which words readers would mark as hard, at which sentence they would first report that something does not fit, how long they would take on each sentence and how easy the whole passage is.
- [The model card](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B) describes the training data, the evidence and the limits of each estimate.

## Read the evidence

- [How far each forecast is from what reader agreement allows](../research/reader_agreement/results.md) measures how much readers agree on each response, explains why the first release fell far short of that limit, and compares the training choices behind the released reader.
- [Single-pass reading trajectories and observed human responses](../research/semantic_tracking/stateful-trajectory-results.md) reports the token-level prototype, held calibration, optional term familiarity, and the limits of evidence for a reader's resolution timing.
- [Combining training objectives and human observations](../research/reading_validation/combination-results.md) compares which combinations improve position ordering, response likelihood and decisions between alternative prefixes.
- [Which human observations help locate difficulty?](../research/reading_validation/selected-data-results.md) compares training on all 24 sources with selected auxiliaries, core observations, and a contextual correction to a text-form baseline.
- [Adapting next-token probabilities to human difficulty](../research/reading_validation/human-surprisal-results.md) compares supervised and offline reward training on standardized causal Qwen inputs.
- [Can two reader groups confirm that one version was faster to read?](../research/reading_validation/clause-replication-results.md) tests a reader-speed adjustment and measures how often the text predictor can support an alert on an identical clause.
- [Predicting how context changes reading time for an identical clause](../research/reading_validation/clause-pool-results.md) compares averaging native tokens with learned pooling and prefix retrieval, and measures FP16 and BF16 on an L4.
- [Choosing a simpler continuation from a fixed reading curve](../research/reading_validation/writing-selector-results.md) compares learned weights for the largest rise, average and final word score with choosing the shorter draft.
- [Training one curve on difficult expressions, sentence reports and rewrite preferences](../research/reading_validation/writing-joint-results.md) compares a shared word-end curve with independent fits on the same source splits.

- [Scoring reading curves and choosing a continuation](../research/reading_validation/writing-curve-benchmark.md) defines the measures. See the [sentence-level curve replay](../research/reading_validation/curve-replay-results.md), [graded cost of a revision choice](../research/reading_validation/writing-decision-results.md), [word-end readout](../research/reading_validation/continuation-choice-results.md) and [larger readout](../research/reading_validation/richer-continuation-results.md).
- [Results and open questions](research/findings-and-gaps.md) summarizes which human observations the model reproduced and which remain open.
- [Token readouts across Qwen, LFM3, and Gemma](research/token_readout/transfer-results.md) covers first reports, evidence spans, and early versus late resolution.
- [Joint training results](research/adaptive_joint/results.md) compares adaptive and fixed source weights with and without retention constraints.
- [Expository writing experiments](research/expository_lora/results.md) compares sentence readouts trained on original and rewritten passages, including a test with and without headings.
- [Reading studies and available data](research/reading-evidence.md) catalogs the human evidence used to plan the evaluations.

## Reproduce the research

- [Training protocol](research/training-protocol.md) defines the tasks, evaluation criteria, and experimental setup.
- [Execution plan](research/execution-plan.md) records the stages, completed work, and remaining acceptance criteria.
- [Mathematical formulation](research/mathematical-formulation.md) specifies the causal pass and the position-specific readouts.
- [Observation model](research/observation-model.md) describes which human observations can support each kind of readout.
- [Joint training plan](research/joint-training-plan.md) and [observation-specific losses](research/union_training/observation-protocol.md) describe how different datasets supervise a shared model.
- [Research document catalog](catalog.md) lists the full English collection.

The English collection links each document to its original research record under `research/`. Some of those original files are part of sealed experiment inputs, which depend on their exact bytes. Historical notes use machine-assisted English translations. Consult the linked original and run artifacts for exact protocol wording and numerical decisions. Quoted stimuli, code, and literal source identifiers may retain their original language.
