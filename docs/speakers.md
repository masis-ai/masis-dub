# Speaker detection

Use `--redo lines` to rerun detection on a saved project. Save existing edits separately first. A supplied script takes precedence over automatic detection. Without a script, ECAPA computes voice fingerprints. Sortformer can add local turn boundaries. Its four channels are local to overlapping 24-second windows, so they never serve as persistent cast IDs.

## Automatic voice matching

With no speaker count supplied, the detector compares ECAPA fingerprints at the original speed and at 80% speed. The second pass is local and only affects matching. The reference audio and timecodes remain unchanged. Two cuts of the same clustering tree let the detector group weak takes while keeping similar voices separate when each has enough consistent examples. A brief response usually joins an existing voice. Several matching short responses can establish a new one.

Lines within a confirmed turn vote together. Short replies get a small preference for voices heard nearby. Across turns, the detector looks for the best sequence of speakers, penalizing assignments that contradict a detected change. When only one voice profile exists, a change can introduce one reusable alternate label for review. An explicit `--speakers` count still uses fixed-count clustering.

## Optional models

- `--diarizer sortformer --diarizer-model /path/to/sort.onnx` uses the [cgus ONNX export of NVIDIA Sortformer 2.1](https://huggingface.co/cgus/diar_streaming_sortformer_4spk-v2.1-onnx/tree/6418561696a11506e38eb0babd64d7d1081554d5). Tested SHA-256 is `82b9c735e1cfc6b36b4ff8a994d9a0573e922d0e80a58a8553b2c58f7aff0c00`. Auto mode uses the same file at `~/.masis-dub/models/turns/sort.onnx` when installed. It falls back to ECAPA if unavailable. Explicit model selection reports failures. Use `--diarizer ecapa` to disable turn inference.
- `--diarizer community --diarizer-model /approved/local/pipeline` uses pyannote.audio 4 and a separately obtained [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) pipeline. This path has not been benchmarked here.
- `--face-model /path/to/face.onnx` uses OpenCV and [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Mouth motion can support continuity within a shot. No face identity is stored. Expect few detections for animated characters. Only video jobs can provide visual evidence.
- `--dialogue-context` sends batches of timed text to the selected translation backend for one extra analysis pass. It can suggest turn relationships and flag misplaced words. Only predefined decisions are accepted. The cloud worker enables this pass for unscripted jobs. The CLI leaves it off by default.

Install the optional CPU dependencies with `pip install '.[turns]'`. Model files are separate downloads. Use the model providers' terms.

## Review

Studio's Review filter shows questionable assignments and timing. The low, medium and high indicators are heuristics, not probabilities. Compare original and dub, then select a voice and re-voice the line. Timing flags can remain after a voice change because transcript boundaries still need checking. Old jobs without detection metadata stay readable.

Run `python -m unittest discover -s tests` for the offline regression suite. Never infer speaker accuracy from the number of clusters alone.

## Development check on the three existing two-minute examples

I marked 84 adjacent cue pairs as same-speaker or speaker-change based on the clips, captions and dialogue. For each original cue, I used the new line containing its midpoint, or the closest line if that fell in a gap. I then compared the two speaker IDs for each pair. These pairs were selected during development. This checks continuity on the examples and is not a diarization error rate or an independent accuracy estimate.

| Clip | Pairs | Previous combined errors | New audio and Sortformer errors | New combined errors |
| --- | ---: | ---: | ---: | ---: |
| Sprite Fright | 32 | 3 | 2 | 0 |
| The Amazing Digital Circus | 33 | 4 | 1 | 0 |
| KPop Demon Hunters | 19 | 0 | 1 | 0 |

Both combined runs used the same saved dialogue decisions without visual votes. These checks measure adjacent changes only. They cannot verify that a speaker returning later in a recording keeps the right voice. Unseen clips, overlapping voices, and fresh dialogue decisions can give different results.
