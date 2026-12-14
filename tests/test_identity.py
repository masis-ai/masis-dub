import unittest

import numpy as np

from masis_dub.detection import assign


def line(i, vector, seconds=1.8, boundary="unknown"):
    return {"id": i, "a": i * 4, "b": i * 4 + seconds, "emb": vector, "boundary": boundary}


def labels(lines, count=None, fp=None):
    assign(lines, fp, 0.6, count)
    return [row["speaker"] for row in lines]


class SpeakerIdentity(unittest.TestCase):
    def test_recurring_voices_across_scenes(self):
        rng = np.random.default_rng(321)
        for n in (1, 2, 3, 6, 9):
            with self.subTest(voices=n):
                order = np.concatenate([rng.permutation(n) for _ in range(8)])
                lines = []
                for i, voice in enumerate(order):
                    # Vary the quality and duration of each take independently.
                    v = np.eye(64)[voice] + rng.normal(0, 0.08 if i % 3 else 0.14, 64)
                    lines.append(line(i, v / np.linalg.norm(v), 1.1 + i % 3))
                output = labels(lines)
                self.assertEqual(len(set(output)), n)
                self.assertEqual(output, [output[list(order).index(k)] for k in order])

    def test_brief_outliers_do_not_create_new_voices(self):
        x = np.eye(16)
        lines = [line(i, x[i % 2]) for i in range(12)]
        lines += [line(i + 12, x[i + 2], 1.1) for i in range(10)]
        self.assertEqual(len(set(labels(lines))), 2)
        self.assertTrue(all(row["confidence"] == "low" for row in lines[12:]))

    def test_short_dialogue_without_long_takes(self):
        lines = [line(i, np.eye(3)[i % 3], 0.65) for i in range(15)]
        output = labels(lines)
        self.assertEqual(len(set(output)), 3)
        self.assertEqual(output, output[:3] * 5)

    def test_recurring_brief_voice_among_long_speakers(self):
        lines = [line(i, np.eye(3)[i % 3], 0.7 if i % 3 == 2 else 2.0) for i in range(18)]
        output = labels(lines)
        self.assertEqual(len(set(output)), 3)
        self.assertEqual(output, output[:3] * 6)

    def test_distinct_guest_in_one_long_take(self):
        x = np.eye(2)
        lines = [line(i, x[0]) for i in range(10)] + [line(10, x[1], 3)]
        output = labels(lines)
        self.assertNotEqual(output[0], output[-1])

    def test_alternating_identical_voices_reuse_labels(self):
        lines = [line(i, np.array([1.0, 0.0]), boundary="change") for i in range(24)]
        output = labels(lines)
        self.assertEqual(len(set(output)), 2)
        self.assertEqual(output, output[:2] * 12)
        self.assertTrue(all(row["confidence"] == "low" for row in lines[1::2]))

    def test_discourages_false_positives_in_narration(self):
        lines = [line(i, np.array([1.0, 0.0])) for i in range(10)]
        lines[3]["boundary"] = "change"
        output = labels(lines)
        self.assertEqual(output[4:], output[:1] * 6)

    def test_override_stays_bounded(self):
        lines = [line(i, np.eye(5)[i % 5], boundary="change") for i in range(20)]
        self.assertEqual(len(set(labels(lines, count=2))), 2)

    def test_same_turn_uses_longer_take(self):
        x = np.eye(2)
        lines = [line(i, x[i % 2]) for i in range(12)]
        lines += [line(12, x[0], 0.3), line(13, x[1], 3, "same")]
        output = labels(lines)
        self.assertEqual(output[-2:], [output[1]] * 2)

    def test_second_view_can_separate_similar_voices(self):
        class TwoViews:
            def slower(self, a, b):
                return np.eye(3)[1 + int(a / 4) % 2]

        x = np.eye(3)
        lines = [line(i, (x[0] + 0.75 * x[1 + i % 2]) / 1.25) for i in range(16)]
        original = [row["emb"].copy() for row in lines]
        output = labels(lines, fp=TwoViews())
        self.assertEqual(len(set(output)), 2)
        self.assertEqual(output, output[:2] * 8)
        np.testing.assert_equal([row["emb"] for row in lines], original)

    def test_ambiguous_reply_uses_existing_alternative(self):
        x = np.eye(2)
        lines = [line(i, x[i % 2]) for i in range(12)]
        lines += [
            line(12, x[0]),
            line(13, np.array([0.8, 0.6]), 0.5, "change"),
            line(14, x[0], 1.8, "change"),
        ]
        output = labels(lines)
        self.assertEqual(output[-3:], output[:3])
        self.assertEqual(lines[13]["confidence"], "low")

    def test_missing_audio_keeps_change_evidence(self):
        lines = [line(i, None, boundary="change") for i in range(6)]
        output = labels(lines)
        self.assertEqual(len(set(output)), 2)
        self.assertTrue(all(row["confidence"] == "low" for row in lines))
