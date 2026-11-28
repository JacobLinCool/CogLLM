#!/usr/bin/env python3
"""Run the CogLLM v0.2 reader on an English passage."""

import argparse
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


HOSTED_ANALYSIS = "https://jacoblincool-cogllm.hf.space/gradio_api/call/analyze"
WORD_LABEL = "Native English readers would mark the word as hard"
SENTENCE_LABEL = "A reader first reports that the sentence does not fit"


def analyze_hosted(text):
    request = Request(
        HOSTED_ANALYSIS,
        data=json.dumps({"data": [text, WORD_LABEL, SENTENCE_LABEL]}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        event_id = json.load(response)["event_id"]
    event = None
    with urlopen(f"{HOSTED_ANALYSIS}/{event_id}", timeout=180) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                event = line[7:]
            if line.startswith("data: ") and event in {"complete", "error"}:
                payload = json.loads(line[6:])
                if event == "error":
                    raise RuntimeError(f"CogLLM analysis failed: {payload}")
                return payload[-1]
    raise RuntimeError("The Space closed the stream before the analysis completed.")


def analyze_local(text, source, reader, backbone):
    if not (source / "release" / "reader.py").is_file():
        raise ValueError("--local-source must point to the CogLLM v0.2 Space source.")
    sys.path.insert(0, str(source.resolve()))
    from release.reader import ReaderModel

    return ReaderModel.load(reader, backbone, max_tokens=512).analyze(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 file with one English passage")
    invocation = parser.add_mutually_exclusive_group(required=True)
    invocation.add_argument("--hosted", action="store_true", help="send the passage to the public Space")
    invocation.add_argument("--local-source", type=Path, help="folder containing the v0.2 Space source")
    parser.add_argument("--reader", type=Path, help="local v0.2 reader snapshot")
    parser.add_argument("--backbone", type=Path, help="local pinned Qwen snapshot")
    args = parser.parse_args()
    if args.hosted and (args.reader is not None or args.backbone is not None):
        parser.error("--reader and --backbone are for local analysis")
    if args.local_source and (args.reader is None or args.backbone is None):
        parser.error("local analysis requires --reader and --backbone")

    try:
        with args.input.open(encoding="utf-8", newline="") as passage:
            text = passage.read()
        if not text.strip() or len(text) > 32768:
            raise ValueError("Provide a nonempty passage of at most 32,768 characters and 512 model tokens.")
        result = (
            analyze_hosted(text)
            if args.hosted
            else analyze_local(text, args.local_source, args.reader, args.backbone)
        )
        if not isinstance(result, dict) or not {"tokens", "words", "sentences", "passage"} <= result.keys():
            raise RuntimeError("The response does not match the CogLLM v0.2 result schema.")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, IndexError) as error:
        parser.exit(1, f"CogLLM: {error}\n")


if __name__ == "__main__":
    main()
