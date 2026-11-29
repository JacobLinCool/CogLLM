---
language:
  - en
base_model: Qwen/Qwen3.5-2B
license: cc-by-nc-sa-4.0
tags:
  - reading-comprehension
  - readability
  - psycholinguistics
  - eye-tracking
  - gradio
---

# CogLLM Reader for Qwen3.5-2B

CogLLM estimates how groups of readers respond to a text. It was fitted jointly on many kinds of response recorded in published reading studies, such as marking hard words, rating difficulty, looking back at earlier text and judging whether a sentence fits. Each forecast is judged against how much the readers themselves agree, because readers agree closely on some responses and hardly at all on others. The model reads the states of the frozen Qwen3.5-2B text model at several depths and adds a small fitted reader on top. It generates no text. [Open the app](https://huggingface.co/spaces/JacobLinCool/CogLLM)

## What the app shows

The app shows the response types that meet four conditions: readers agree on them or their group means are clean, the study used English texts, the forecast reached at least half of the correlation that reader agreement allows on held-out material, and the unit is something every passage has (a word, a sentence or the whole passage). Two eye-tracking measures of where a reader's eyes first go back also met these conditions. We left them out because their forecasts did not follow the texts' changes, as described under the limits.

| Output | What the readers did | Unit |
| --- | --- | --- |
| Hard for native readers, hard for non-native readers | Ten native and ten non-native speakers marked the words they found hard in English news and Wikipedia paragraphs. The value is the share who would mark the word. | A word, read together with the end of the passage |
| First reports a misfit | Readers saw a story one sentence at a time and pressed one key when a sentence fit what came before and another when it did not. The value is the chance that a reader who has not yet reported a misfit does so at this sentence. | A sentence after the first |
| Seconds to read and judge | The time those readers took to read each sentence and press a key | A sentence after the first |
| Passage ease | Teachers compared pairs of school texts and judged which was easier. Higher values are easier. | The whole passage |

The forecast at a word or sentence depends only on the text up to it. The marking of hard words also reads the end of the passage, because those annotators saw the whole paragraph.

## How closely it follows readers

Readers of the same text do not all respond alike. For every response type we measured how much of the variation between text means is real and how much is reader sampling. From this *reliability* follows the highest correlation that any forecast could reach with the observed means, which we call the attainable correlation. The table compares the forecast with the observed means on development material: texts from material families that took no part in fitting or in choosing when to stop. Correlations run from −1 to 1, and higher is better.

| Output | Development units | Material families | Correlation | Attainable |
| --- | ---: | ---: | ---: | ---: |
| Hard for native readers | 1,548 words | 7 | 0.70 | 0.93 |
| Hard for non-native readers | 1,548 words | 7 | 0.70 | 0.93 |
| First reports a misfit | 118 sentences | 4 | 0.61 | 0.97 |
| Seconds to read and judge | 118 sentences | 4 | 0.74 | 0.95 |
| Passage ease | 204 passages | 200 | 0.71 | 0.85 |

Over all response types we group the endpoints by reader agreement and report the mean share of the attainable correlation that the forecasts reach. A share of 1 means the forecast is as close as reader sampling allows.

| Response types | Endpoints counted | Attained share |
| --- | ---: | ---: |
| Readers agree | 13 | 0.75 |
| Clean group mean | 9 | 0.65 |
| Group mean half noise | 8 | 0.40 |
| Group mean mostly noise | 13 | 0.38 |

## How it was trained

We fitted 62 response types from 24 sources jointly. The Qwen3.5-2B text model stays frozen and runs in FP32. At each reading stop we take its states after layers 6, 12, 18 and 24, normalise each, project the four to one shared vector of 64 values and pass it through a tanh. Each response type reads that vector through its own head, with the likelihood that suits it: categories, a rating scale, a continuous value, or the first event along a sequence of sentences. Each response type's loss was weighted by its reliability, and each source counts equally. Training stopped at the step with the lowest loss on validation families held out from the fitting material. The reader has 541,999 parameters. Of two training seeds we release the one with the lower validation loss.

Reading four depths rather than the final layer alone raised the first group's share by about 0.1, most on the response types that more training material had stopped improving. Adding word surprisal and word-level features brought no further gain, and neither did training low-rank updates inside the backbone in the one setting we tried.

Before fitting we checked that the state at a stop does not depend on later text: replacing or removing the text after a stop moved that state by at most 1.1 × 10⁻⁵ in relative size, and padding by 1.6 × 10⁻⁵. Loading the backbone in BF16 broke this property, with changes up to 0.11, so the release keeps FP32.

## Limits

- **Groups, not individuals.** The forecasts are shares, chances and means over the readers of each study. Apart from native and non-native speakers in the hard-word marking, the model takes no reader background.
- **The studies' materials.** News and Wikipedia paragraphs, short stories and school texts. A passage of another kind, such as a technical manual or a legal text, lies outside what the evidence covers.
- **High correlations can come from position alone.** Several studies showed readers more than one version of the same text. A forecast can match the differences between positions in a text, such as a first region against a late one, and still miss what the study changed. For the two eye-tracking readback measures, the correlation between the forecast and observed differences across versions was −0.02 and 0.03, over 1,072 and 113 matched positions, although their overall correlations were 0.95 and 0.87. The app therefore leaves them out.
- **The misfit forecast misses many contradictions.** Across the version differences of the misfit study the same correlation is 0.65, over 59 sentences of four stories. In three of the four, 44% to 57% of the readers who had not yet reported anything reported the contradicting sentence. The forecast rose there to 12% and 28% in two stories and stayed near 2% in the third. A low value is no assurance that a passage is consistent.
- **Few families for two outputs.** The misfit and time forecasts were checked on four story families and the hard-word marking on seven. The intervals in the second table treat the response types as fixed.
- **Not yet checked on the formal holdouts.** Three studies were kept aside for a final test and have not been scored.
- **Other heads.** The weights hold a head for every one of the 62 response types, including those of the German, Dutch, Czech, Turkish and Mandarin studies. The app shows only the five above; `reader.json` records the development score of every head.

## Download and run

The download contains the reader weights, `reader.json` with the scale and development score of every response type, and a manifest with their SHA-256 hashes. The Qwen weights and tokenizer come separately from revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. On development documents of the five shown response types, the released code on a CPU reproduced the forecasts made during training on a GPU to within 4 × 10⁻⁵. [Inference source](https://huggingface.co/spaces/JacobLinCool/CogLLM/tree/main) · [Qwen backbone](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)

With the Space source checked out and its `requirements.txt` installed, the reader runs on a CPU:

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from release.reader import ReaderModel   # from the Space source

reader = Path(snapshot_download("JacobLinCool/CogLLM-Qwen3.5-2B"))
backbone = Path(snapshot_download("Qwen/Qwen3.5-2B", revision="15852e8c16360a2fea060d615a32b45270f8a8fc"))
model = ReaderModel.load(reader, backbone)          # checks every file against its hash
result = model.analyze("The committee postponed its decision. A new report will be ready next month.")
print(result["passage"], result["sentences"][1])
```

## Training data and their terms

The weights contain no texts or responses from these sources. Several sources allow only research or non-commercial use of their data, so the weights are released for research and non-commercial use. For some sources the authors state no terms for the data apart from the paper's licence.

| Source | Study | Language | Terms recorded for the data |
| --- | --- | --- | --- |
| AmbiStory | [Gehring & Roth, \*SEM 2025](https://aclanthology.org/2025.starsem-1.12) | English | None stated |
| Blott | [2021](https://doi.org/10.1037/xlm0000936), [2023](https://doi.org/10.1080/23273798.2022.2159992) | English | CC BY 4.0 |
| CLEAR | [Crossley et al.](https://doi.org/10.3758/s13428-022-01802-x) | English | CC BY-NC-SA 4.0 |
| CompLex | [Shardlow et al., SemEval-2021 Task 1](https://aclanthology.org/2021.semeval-1.1) | English | CC BY 4.0 |
| Context readback | [Paape & Vasishth](https://doi.org/10.1016/j.jml.2026.104748) | English | CC BY-NC 4.0 |
| Currie | [Currie et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7986958/) | English | CC BY 4.0 |
| CWI | [Yimam et al., 2017](https://aclanthology.org/I17-2068), [2018](https://aclanthology.org/W18-0507) | English | CC BY 4.0 |
| Czech misreadings | [Ceháková & Chromý](https://doi.org/10.1371/journal.pone.0288817) | Czech | Paper CC BY; data terms not stated |
| First look back | Paape, [English](https://doi.org/10.5070/g6011182) and [German](https://doi.org/10.5070/G601139) studies | English, German | CC BY 4.0 |
| Frick | [Frick & Schüler, 2026](https://doi.org/10.3758/s13421-026-01900-7) | English | Paper CC BY 4.0; data terms not stated |
| Kerwer | [Kerwer et al., 2021](https://doi.org/10.1525/collabra.18898) | English | Scientific use; redistribution CC BY-NC-SA 4.0 |
| Oliver | [Oliver et al.](https://doi.org/10.1525/collabra.200) | English | CC0 1.0 |
| OneStopQA | [Berzak, Malmaud & Levy, 2020](https://aclanthology.org/2020.acl-main.507) | English | CC BY-SA 4.0 |
| OneStop rereading | [OneStop Eye Movements](https://www.nature.com/articles/s41597-025-06272-2) | English | Reuse terms in the paper's usage notes |
| PLABA-EVAL | Bian, Yoon & Komachi, READI 2026 | English | CC BY 4.0 |
| Qiao | [Qiao & Lagnado](https://escholarship.org/uc/item/1zj2p06s) | English | Paper CC BY 4.0; data terms not stated |
| RACE answers | Berzak et al. reader study on [RACE](https://www.cs.cmu.edu/~glai1/data/race/) | English | Non-commercial research |
| Rodger | [Rodger et al., 2026](https://doi.org/10.1017/bpp.2025.10028) | English | CC BY 4.0 |
| SCARECROW | [Dou et al., 2022](https://aclanthology.org/2022.acl-long.501) | English | Research use |
| Student annotations | Thome, Hertweck & Conrad, JEDM | German | Research use |
| TextComplexityDE | [Naderi et al.](https://arxiv.org/abs/1904.07733) | German | MIT; Wikipedia sentences CC BY-SA |
| Turkish sentence difficulty | [Karasekreter et al.](https://doi.org/10.5281/zenodo.22775520) | Turkish | CC BY 4.0 |
| Yadav | [Yadav et al., 2025](https://sites.socsci.uci.edu/~rfutrell/papers/yadav2025revisiting.pdf) | German, Dutch | CC BY 4.0 |
| Zhan | [Zhan, Levy & Kehler, 2020](https://doi.org/10.1371/journal.pone.0237012) | Mandarin | CC BY 4.0 |

The weights and response scales in this repository are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (see LICENSE): they may be used and adapted for research and other non-commercial purposes, with attribution, and adaptations are shared under the same terms. The code that runs them is released under the MIT License, in the [GitHub repository](https://github.com/JacobLinCool/CogLLM) and the [Space](https://huggingface.co/spaces/JacobLinCool/CogLLM). Qwen publishes its backbone under Apache 2.0.
