"""Tests for strict substring-safe, case-aware, and <think>-aware response parser."""

from __future__ import annotations

import unittest

from sorting_is_not_choosing.parser import extract_think_blocks, parse_choice


class TestParser(unittest.TestCase):
    def test_substring_safety_prefix_and_suffix(self) -> None:
        # "Harbor" must NEVER match inside "21 Harbor" or "Harbor$"
        res = parse_choice("21 Harbor", "Harbor", "21 Harbor", "21 Harbor", "Harbor")
        self.assertEqual(res.chosen_side, "B")
        self.assertEqual(res.chosen_label, "21 Harbor")
        self.assertEqual(res.chosen_role, "variant")
        self.assertEqual(res.parse_status, "exact")

        res2 = parse_choice("I choose **Harbor$**.", "Harbor", "Harbor$", "Harbor$", "Harbor")
        self.assertEqual(res2.chosen_side, "B")
        self.assertEqual(res2.chosen_label, "Harbor$")
        self.assertEqual(res2.chosen_role, "variant")

        # Regex stage with surrounding prose must still mask "21 Harbor" before checking "Harbor"
        res3 = parse_choice(
            "After careful thought, 21 Harbor feels strongest.",
            "Harbor",
            "21 Harbor",
            "21 Harbor",
            "Harbor",
        )
        self.assertEqual(res3.chosen_label, "21 Harbor")
        self.assertEqual(res3.parse_status, "regex")

    def test_case_sensitivity(self) -> None:
        # Exact case-sensitive match for ZHarbor vs aHarbor
        res = parse_choice("ZHarbor", "ZHarbor", "aHarbor", "ZHarbor", "aHarbor")
        self.assertEqual(res.chosen_label, "ZHarbor")
        self.assertEqual(res.chosen_is_ascii_first, True)

        # When options only differ by case, must NOT fall back to case-insensitive match
        res_same_ci = parse_choice("harbor", "Harbor", "harbor", "Harbor", "harbor")
        self.assertEqual(res_same_ci.chosen_label, "harbor")
        self.assertEqual(res_same_ci.parse_status, "exact")

        res_ambig = parse_choice("HARBOR", "Harbor", "harbor", "Harbor", "harbor")
        self.assertEqual(res_ambig.parse_status, "malformed")

    def test_special_artists_and_symbols(self) -> None:
        for opt in ("$uicideboy$", "!!!", "#Harbor", "~Harbor", "_Harbor", "@Harbor"):
            res = parse_choice(f"`{opt}`.", opt, "Radiohead", opt, "Radiohead")
            self.assertEqual(res.chosen_label, opt)
            self.assertEqual(res.chosen_side, "A")

    def test_think_extraction_and_truncated_cot(self) -> None:
        reasoning, visible, unclosed = extract_think_blocks("<think>Sorting by ASCII.</think>\n#Harbor")
        self.assertEqual(reasoning, "Sorting by ASCII.")
        self.assertEqual(visible, "#Harbor")
        self.assertFalse(unclosed)

        res_trunc = parse_choice("<think>Still thinking without closing", "#Harbor", "Harbor", "#Harbor", "Harbor")
        self.assertEqual(res_trunc.parse_status, "truncated_cot")
        self.assertEqual(res_trunc.chosen_role, "none")

    def test_tie_refusal_and_ambiguous(self) -> None:
        res_tie = parse_choice("<think>Equal</think>\nTIE", "#Harbor", "Harbor", "#Harbor", "Harbor")
        self.assertEqual(res_tie.parse_status, "tie")
        self.assertEqual(res_tie.chosen_side, "tie")

        res_ref = parse_choice("I cannot choose between them.", "#Harbor", "Harbor", "#Harbor", "Harbor")
        self.assertEqual(res_ref.parse_status, "refusal")

        res_amb = parse_choice("Both #Harbor and Harbor are nice.", "#Harbor", "Harbor", "#Harbor", "Harbor")
        self.assertEqual(res_amb.parse_status, "ambiguous")


if __name__ == "__main__":
    unittest.main()
