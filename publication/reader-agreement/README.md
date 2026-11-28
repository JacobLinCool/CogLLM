# What CogLLM Recovers from Human Reading Studies

This short paper examines how CogLLM learns from 62 response types across 24 sources, how reader agreement sets an empirical reference for scoring, and when sharing a representation affects forecasts. It reports the v0.2.0 reader and separate final-layer training comparisons. The aggregate results accompany the paper.

## Paper and evidence

- `CogLLM-reading-responses.pdf` is the finished paper.
- `CogLLM-reading-responses.tex` is its editable source. Run `pdflatex` twice on the file to resolve table references.
- `reading-response-evidence.json` contains the endpoint counts, correlations, within-version contrasts, training comparisons and directed cross-source results reported in the paper. The file lists the original result records. The release omits source stimuli, participant records and the training packet. Consult the [model card](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B/tree/6b203f27dbc8f4ebc8afca64d4ebb86cc2a674e9) for the source studies and their recorded data terms.

## Agent skill

Install the `cogllm-reading` folder in your agent's skills directory, then invoke `$cogllm-reading` on an English passage or two versions of the same passage. The skill supports the [hosted reader](https://huggingface.co/spaces/JacobLinCool/CogLLM) and a local installation of the [pinned Space source](https://huggingface.co/spaces/JacobLinCool/CogLLM/tree/36eadbb9a24f9bdbfc081234ba809add0e505dbd). See [SKILL.md](cogllm-reading/SKILL.md) for invocation, model outputs and interpretation.
