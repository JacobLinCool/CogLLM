# CogLLM documentation

[Try the public app](https://huggingface.co/spaces/JacobLinCool/CogLLM) or [read the model card](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B).

## Paper

- [What CogLLM Recovers from Human Reading Studies](../publication/reader-agreement/README.md) is the short paper on the v0.2.0 reader, with its evidence file and an agent skill for the hosted reader.

## The released reader

- [How far each forecast is from what reader agreement allows](../research/reader_agreement/results.md) measures how much readers agree on each response, compares the training choices behind the released reader, and lists the limits of the evidence.
- [Reader-agreement protocol](../research/reader_agreement/protocol.md) defines the agreement measure, the scoring rule and every training comparison before it was run.
- [Reader background](../research/reader_background/results.md) measures how much reader groups differ and tests an optional background input on PoTeC.
- [Release verification](../release/v0.2.0-verification.json) records that the exported reader and the hosted app reproduce the training forecasts.

## The training method

- [Observation models](../research/union_training/observation-protocol.md) explain how each of the different kinds of human response becomes a loss at the point where the study measured it. The per-source rules are in [observation contracts A](../research/union_training/observation-contracts-a.md) and [B](../research/union_training/observation-contracts-b.md).
- [Mathematical formulation](../research/mathematical-formulation.md) and [observation model](../research/observation-model.md) state the causal pass and the readouts formally.
- [Formal holdout plan](../research/union_training/holdout-plan.md) fixes the studies kept out of all development, to be scored once at the end.
- [Readers on other backbones](../research/backbone_transfer/results.md) compares Qwen3.5-2B, LFM3-1.7B and Gemma 4 E2B on the same texts.

## Background

- [Reading studies and available data](../research/reading-evidence.md) catalogues the human evidence the sources were chosen from, and [the observation registry](../research/stage-1-observations.md) records which observations each study can provide.
- [Earlier experiments](../research/past-experiments.md) summarises what the narrower readouts before the current reader tried and found.
- Source and licence notes sit next to the code that reads each source, in `research/semantic_tracking/*-source*.md`, `research/stage6/*-audit.md` and `research/union_training/source-catalog.json`.

Most notes under `research/` are the original records in Chinese. Some are hash-pinned inputs of sealed runs and are kept byte for byte, so a few of their links point to files removed in the cleanup of 2026-11-29.
