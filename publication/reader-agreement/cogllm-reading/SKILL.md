---
name: cogllm-reading
description: Use the released CogLLM reader to forecast study-defined responses to a short English passage or compare an original with a rewrite. Use for likely hard words, passage ease, sentence-by-sentence consistency reports, and reading-and-judgment time. Use a separate workflow for proofreading, fact-checking, individual assessment, or general readability grades.
---

# CogLLM Reading

Keep the input verbatim, with enough preceding context for the question. Analyze one English passage of up to 512 model tokens per call. Use separate calls for an original and a rewrite. If a larger text needs excerpts, disclose each excerpt's boundaries because the forecast depends on the supplied context.

Use `scripts/analyze.py` from this skill folder and read its JSON. Use the local reader for passages that should stay local. The `--hosted` option sends the full passage to the public Hugging Face Space. Use it for text eligible to be sent to that service. If inference fails, report the missing result. Attribute any independent editorial observation to your own review.

```sh
python3 scripts/analyze.py passage.txt --hosted
python3 scripts/analyze.py passage.txt --local-source /path/to/space-source \
  --reader /path/to/reader-snapshot --backbone /path/to/backbone-snapshot
```

For a local installation, use the [Space source at the v0.2.0 release](https://huggingface.co/spaces/JacobLinCool/CogLLM/tree/36eadbb9a24f9bdbfc081234ba809add0e505dbd), its inference dependencies, the [v0.2.0 reader snapshot](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B/tree/6b203f27dbc8f4ebc8afca64d4ebb86cc2a674e9), and the [pinned Qwen3.5-2B snapshot](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). Pass snapshot directories with their revision names intact. The released requirements file targets Linux CPU. Follow the model card for platform-specific setup.

| Field | Interpretation |
| --- | --- |
| `cwi_native_marked`, `cwi_nonnative_marked` | Estimated proportions of the study's native and non-native annotators who would mark a word as hard after seeing the whole paragraph. Preserve the two populations. |
| `frick_first_report.hazard` | Conditional chance of a first inconsistency report at this sentence among readers who have reached it without reporting one. |
| `frick_first_report.first` | Chance of a first report specifically at this sentence, including the chance the reader reaches it without reporting earlier. For a whole passage use `frick_first_report.anywhere` when present. |
| `frick_log_keypress_seconds.seconds` | Exponentiated fitted mean log time to read and judge a sentence in the study. The estimate is in seconds. |
| `clear_excerpt_easiness` | Passage ease on the CLEAR training scale, where higher is easier. `clear_excerpt_easiness.percentile` is relative to the fitting excerpts. The `.scale` field describes the fitted response distribution. |

Sentence forecasts begin at the second sentence. Use the half-open `start` and `end` character offsets into each original input when quoting a span. `exact_stop` marks whether the model token ends at that character boundary. Align equivalent words or sentences explicitly before computing a change between versions. Mark a word or sentence based on its score and the editorial question. A low misfit estimate can occur at a contradiction, and an estimated difference between two drafts is a forecast for a study population. Check proposed edits independently for changes in meaning. Cite the [CogLLM model card](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B) for study populations, evaluation material, and limitations.
