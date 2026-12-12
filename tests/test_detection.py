import unittest
import numpy as np
from masis_dub.detection import detect
from masis_dub.turns import Turns


class Boundaries(unittest.TestCase):
    def run_case(self, words, labels, hints=None, visual=None):
        p = np.eye(2)[labels]
        turns = Turns([(0, 0.1, p)])
        # Deliberately identical fingerprints, even across rapid speaker changes.
        return detect(
            words,
            np.ones(40000),
            8000,
            lambda a, b: np.array([1.0, 0.0]),
            turns,
            context=lambda lines: hints or {},
            visual=visual,
        )

    def test_shared_voiceprint_no_pause(self):
        lines = self.run_case(
            [(0, 0.7, "You"), (0.7, 1.6, "ready"), (1.6, 2.4, "Always"), (2.4, 3.4, "ready")],
            [0] * 16 + [1] * 24,
            {1: "continue"},
        )
        self.assertEqual([l["text"] for l in lines], ["You ready", "Always ready"])
        self.assertNotEqual(lines[0]["speaker"], lines[1]["speaker"])
        self.assertTrue(lines[1]["review"])
        self.assertEqual(lines[1]["ref"], 1)

    def test_single_word_response(self):
        lines = self.run_case([(0, 0.8, "Are"), (0.8, 1.6, "you"), (1.6, 2.4, "Okay!")], [0] * 16 + [1] * 12)
        self.assertEqual([l["text"] for l in lines], ["Are you", "Okay!"])
        self.assertNotEqual(lines[0]["speaker"], lines[1]["speaker"])

    def test_multiple_exemplars(self):
        # The third utterance sounds like the first, but unlike the middle one.
        words = [(0, 1.5, "Hello."), (1.5, 3.0, "How are you?"), (3.6, 5.0, "Hello?")]
        vectors = np.array([[1.0, 0.0, 0.0], [0.33, 0.944, 0.0], [0.35, 0.04, 0.936]])
        fp = lambda a, b: vectors[0 if a < 1 else 1 if a < 3 else 2]
        t = Turns([(0, 0.1, np.ones((60, 1)))])
        for hint in ("unknown", "change"):
            lines = detect(words, np.ones(48000), 8000, fp, t, context=lambda ls: {1: "same", 2: hint})
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0]["speaker"] == lines[2]["speaker"], hint == "unknown")

    def test_greeting(self):
        lines = self.run_case([(0, 0.32, "Mr."), (0.32, 0.86, "Snail.")], [0] * 15)
        self.assertEqual([l["text"] for l in lines], ["Mr. Snail."])
        self.assertLess(lines[0]["end"], 1.1)

    def test_reaction_and_uncertain(self):
        lines = self.run_case(
            [(0, 0.5, "Wow!"), (0.5, 1.1, "Huh?"), (1.2, 2, "Hi!")], [0] * 25, {1: "continue", 2: "continue"}
        )
        self.assertEqual(len(lines), 3)
        words = [(0, 0.3, "Mr."), (0.3, 0.95, "Snail.")]
        lines = detect(words, np.ones(20000), 8000, lambda a, b: None, Turns())
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(l["review"] for l in lines))

    def test_carry_preserves_word_order_and_times(self):
        words = [(0, 0.5, "hunters"), (0.5, 1.2, "this"), (3, 3.5, "is"), (3.5, 4, "it")]
        lines = self.run_case(words, [0] * 20 + [1] * 23, {1: "carry"})
        self.assertEqual([l["text"] for l in lines], ["hunters", "this is it"])
        self.assertEqual(lines[0]["reference_text"], "hunters this")
        self.assertLess(lines[0]["end"], 1.4)
        self.assertGreater(lines[1]["start"], 2.8)

    def test_overlapping_channels_abstain(self):
        t = Turns([(0, 0.08, np.ones((40, 2)))])
        self.assertEqual(t.compare(0, 1, 1, 2), 0)
        self.assertEqual(t.compare(0, 1, 2, 9), 0)

    def test_different_window_channels_are_local(self):
        t = Turns([(0, 0.1, np.ones((10, 1))), (2, 0.1, np.ones((10, 1)))])
        self.assertEqual(t.compare(0, 0.5, 2, 2.5), 0)

    def test_no_camera_or_backend(self):
        def unavailable(_):
            raise RuntimeError()

        lines = detect(
            [(0, 0.9, "Yes!"), (0.9, 1.7, "Wait!")],
            np.ones(24000),
            8000,
            lambda a, b: np.array([1.0, 0.0]),
            Turns(),
            context=unavailable,
            visual=unavailable,
        )
        self.assertEqual(len(lines), 2)
        self.assertEqual([l["id"] for l in lines], [0, 1])


if __name__ == "__main__":
    unittest.main()
