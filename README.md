# CogLLM

CogLLM uses a language model to simulate **measurable human responses to reading**. It estimates how groups of readers respond to a text, on the scales that published reading studies used: which words they mark as hard, where they first say that something does not fit, how long they take and how easy they find a passage. Readers agree closely on some of these responses and hardly at all on others, so we judge every estimate against the agreement of the readers themselves. The public app takes an English passage and marks its words and sentences from one causal pass through the frozen Qwen3.5-2B.

[Try the public Gradio Space](https://huggingface.co/spaces/JacobLinCool/CogLLM) · [Download the reader and read the model card](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B)

## How CogLLM learns from readers

We keep Qwen3.5-2B frozen and train a small reader on its representations of the text. **Each observation contributes a loss for the action the reader took, at the point where the study measured it.** A one-to-five ease rating trains the probabilities of the five ordered responses. In a study where readers could report a contradiction after each sentence, the model learns from how many readers first reported it at each sentence and how many reached the end without reporting it. [Observation models](docs/research/union_training/observation-protocol.md)

The released reader (v0.2.0) is fitted jointly on **62 response types from 24 sources**. It reads the backbone's states at four depths, projects them to one shared vector and gives each response type its own head. Each response type counts by how reliable its group means are, and each source counts equally. [Protocol](research/reader_agreement/protocol.md) · [Results](research/reader_agreement/results.md)

## How closely does it follow readers?

A forecast can correlate with the observed group means only as far as the readers' own sampling noise allows. We call the share of that limit the forecast reaches its *attained share*, from 0 to 1, where higher is better. The table groups the response types by how much readers agree and gives the mean share on development material that took no part in training.

| Response types | Counted | Attained share |
| --- | ---: | ---: |
| Readers agree | 13 | 0.75 |
| Clean group mean | 9 | 0.65 |
| Group mean half noise | 8 | 0.40 |
| Group mean mostly noise | 13 | 0.38 |

The overall correlation can still hide what a model misses. For two eye-tracking measures it came almost entirely from differences between positions in a text, and the forecasts did not follow the changes that the studies made to the texts. The app leaves those two out. [Scores](research/results/reader-agreement/scores-colab.json) · [Version differences](research/results/reader-agreement/version-contrasts.json)

## Read the marks

Paste an English passage of up to 512 model tokens and select **Analyze**. Hover over a word or sentence to see all of its values.

| Mark | What readers did in the study | Correlation on held-out material (attainable) |
| --- | --- | ---: |
| Underline: hard for native or non-native readers | Ten native and ten non-native speakers marked the words they found hard in news and Wikipedia paragraphs | 0.70 (0.93) |
| Shading: first reports a misfit | Readers judged a story sentence by sentence and pressed a key when a sentence did not fit what came before | 0.61 (0.97) |
| Shading: seconds to read and judge | The time those readers took on each sentence | 0.74 (0.95) |
| Card: passage ease | Teachers judged which of two school texts was easier | 0.71 (0.85) |

The misfit estimate misses many contradictions. In held-out stories it rose at the contradicting sentence in two of three cases where about half of the readers reported it, and far less than the readers did. A low value is no assurance that a passage is consistent. [Model card](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B)

## Use the hosted model from Python

Install `gradio_client` and call the app's endpoint. A request sends the passage to the public Hugging Face Space. The last returned value holds every estimate with its character offsets.

```python
from gradio_client import Client

app = Client("JacobLinCool/CogLLM")
*_, result = app.predict(
    "The sensor measures reflected light. Its reading changes when the leaf dries.",
    "Native English readers would mark the word as hard",
    "A reader first reports that the sentence does not fit",
    api_name="/analyze",
)
print(result["passage"], result["words"][:3])
```

For local inference, the [Space source](https://huggingface.co/spaces/JacobLinCool/CogLLM/tree/main) contains the runner and its pinned dependencies, and the [model files](https://huggingface.co/JacobLinCool/CogLLM-Qwen3.5-2B/tree/main) hold the reader weights, the scale of every response type and their SHA-256 manifest. On development documents the released code on a CPU reproduced the training forecasts within 4 × 10⁻⁵, and the hosted app reproduced the local answers within 4 × 10⁻⁵. [Release verification](release/v0.2.0-verification.json)

The research behind the reader, from the observation models to the comparison of training choices, is collected in the [research documentation](docs/README.md).

## Licence

The code in this repository is released under the [MIT License](LICENSE). The reader weights are released under [CC BY-NC-SA 4.0](release/WEIGHTS_LICENSE), for research and non-commercial use, because several of the reading studies they were trained on allow only such use; the [model card](release/MODEL_CARD.md#training-data-and-their-terms) lists each study's terms.

## Citation

```bibtex
@misc{cogllm2026,
  author = {Jhen-Ke Lin},
  title = {{CogLLM: Modeling How Reading Difficulty Changes}},
  year = {2026}
}
```
