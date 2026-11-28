---
title: CogLLM Reader
emoji: 📖
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12"
app_file: app.py
suggested_hardware: cpu-basic
short_description: Estimate how groups of readers respond to an English passage
license: mit
models:
  - __MODEL_ID__
  - Qwen/Qwen3.5-2B
preload_from_hub:
  - Qwen/Qwen3.5-2B __BASE_FILES__ __BASE_REVISION__
---

# CogLLM Reader

Paste an English passage and select **Analyze**. Underlines show which words native or non-native readers would mark as hard. Shading shows at which sentence a reader would first say that something does not fit, or how long a reader would take to read and judge each sentence. The cards above the text give the ease of the whole passage.

Each estimate repeats a measurement from a published reading study, on that study's scale, and describes a group of readers rather than one person. The model card gives the studies, how closely each estimate followed held-out readers, and the limits. [CogLLM model card](https://huggingface.co/__MODEL_ID__/blob/__MODEL_REVISION__/README.md)

This Space accepts up to 512 model tokens per passage and processes one passage at a time on CPU. All estimates for a passage share one causal pass through Qwen3.5-2B.
