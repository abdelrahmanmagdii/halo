"""The trained-token check on hand-built rows: a whole last turn passes, and each fault it exists to catch (an
untrained analysis segment, a trained turn that is not the last, a document with no span, an answer with no channel,
an analysis segment in the context) is reported, on rows past the printed ones too."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trained_tokens import (  # noqa: E402
    IGNORE_INDEX,
    collect_faults,
    find_trained_runs,
    format_reports,
    inspect_collated_rows,
    inspect_row,
)

PIECES = [
    "<|start|>system<|message|>S<|end|>",  # 0
    "<|start|>user<|message|>U<|end|>",  # 1
    "<|start|>assistant<|channel|>analysis<|message|>WHY<|end|>",  # 2
    "<|start|>assistant to=functions.search_cl<|channel|>commentary json<|message|>{}<|call|>",  # 3
    "<|start|>functions.search_cl to=assistant<|channel|>commentary<|message|>[]<|end|>",  # 4
    "<|start|>assistant<|channel|>final<|message|>A<|return|>",  # 5
    "<pad>",  # 6
    "<|start|>assistant<|message|>A<|return|>",  # 7
]
SYSTEM, USER, ANALYSIS, CALL, RESULT, FINAL, PAD, NO_CHANNEL_ANSWER = range(8)


class PieceTokenizer:
    """One token per harmony segment, so a row reads as its list of segments."""

    def decode(self, ids):
        return "".join(PIECES[i] for i in ids)


def labels_from(ids, trained):
    return [token if position in trained else IGNORE_INDEX for position, token in enumerate(ids)]


class TestInspectRow(unittest.TestCase):
    tokenizer = PieceTokenizer()

    def faults(self, ids, trained, required=()):
        report = inspect_row(self.tokenizer, ids, labels_from(ids, trained))
        return report, collect_faults([report], required)

    def test_whole_call_turn_passes(self):
        ids = [SYSTEM, USER, ANALYSIS, CALL]
        report, faults = self.faults(ids, {2, 3}, required=("analysis+call",))
        self.assertEqual(faults, [])
        self.assertEqual([(s.start, s.stop, s.shape) for s in report.spans], [(2, 4, "analysis+call")])
        self.assertEqual(report.spans[0].text, PIECES[ANALYSIS] + PIECES[CALL])

    def test_untrained_analysis_is_a_fault(self):
        ids = [SYSTEM, USER, ANALYSIS, CALL]
        report, faults = self.faults(ids, {3})
        self.assertEqual(report.spans[0].shape, "call")
        self.assertEqual(len(faults), 1)
        self.assertIn("an earlier segment of the same turn carries no loss", faults[0])
        self.assertIn("WHY", faults[0])

    def test_call_after_a_tool_result_has_no_earlier_segment(self):
        ids = [SYSTEM, USER, CALL, RESULT, ANALYSIS, FINAL]
        report, faults = self.faults(ids, {4, 5})
        self.assertEqual(faults, [])
        self.assertEqual(report.spans[0].shape, "analysis+final")

    def test_trained_turn_must_be_the_documents_last(self):
        ids = [SYSTEM, USER, CALL, RESULT, FINAL]
        _, faults = self.faults(ids, {2})
        self.assertEqual(len(faults), 1)
        self.assertIn("not the last of its document", faults[0])

    def test_every_packed_document_needs_one_span(self):
        ids = [SYSTEM, USER, FINAL, SYSTEM, USER, FINAL]
        report, faults = self.faults(ids, {5})
        self.assertEqual(report.documents, 2)
        self.assertEqual(faults, ["row 0: 2 documents but 1 trained spans"])
        _, both = self.faults(ids, {2, 5})
        self.assertEqual(both, [])

    def test_a_span_cut_inside_a_turn_is_a_fault(self):
        ids = [SYSTEM, USER, ANALYSIS, CALL]
        _, faults = self.faults(ids, {2})
        self.assertTrue(any("not one whole assistant turn" in fault for fault in faults), faults)

    def test_required_shape_missing_is_a_fault(self):
        ids = [SYSTEM, USER, FINAL]
        _, faults = self.faults(ids, {2}, required=("analysis+call", "final"))
        self.assertEqual(faults, ["no trained span has the shape analysis+call"])

    def test_an_answer_with_no_channel_is_a_fault_and_not_a_final(self):
        ids = [SYSTEM, USER, NO_CHANNEL_ANSWER]
        report, faults = self.faults(ids, {2}, required=("final",))
        self.assertEqual(report.spans[0].shape, "no-channel")
        self.assertEqual(len(faults), 2, faults)
        self.assertIn("the trained answer has no channel", faults[0])
        self.assertEqual(faults[1], "no trained span has the shape final")

    def test_analysis_in_the_context_is_a_fault(self):
        ids = [SYSTEM, USER, ANALYSIS, CALL, RESULT, ANALYSIS, CALL, RESULT, ANALYSIS, FINAL]
        report, faults = self.faults(ids, {8, 9})
        self.assertEqual(report.spans[0].shape, "analysis+final")
        self.assertEqual(len(faults), 1, faults)
        self.assertIn("2 analysis segments in the turns before the trained one", faults[0])
        self.assertIn("WHY", faults[0])

    def test_analysis_of_an_earlier_packed_document_is_not_context(self):
        ids = [SYSTEM, USER, ANALYSIS, FINAL, SYSTEM, USER, CALL, RESULT, ANALYSIS, CALL]
        report, faults = self.faults(ids, {2, 3, 8, 9})
        self.assertEqual(faults, [])
        self.assertEqual([span.shape for span in report.spans], ["analysis+final", "analysis+call"])

    def test_a_label_that_is_not_the_token_raises(self):
        with self.assertRaises(ValueError):
            find_trained_runs([SYSTEM, USER, FINAL], [IGNORE_INDEX, IGNORE_INDEX, CALL])


class Column:
    """A one-row batch column with the two calls the check makes on a tensor."""

    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return self

    def tolist(self):
        return self.values


class TestInspectCollatedRows(unittest.TestCase):
    def test_padding_is_dropped_and_rows_past_the_printed_ones_are_checked(self):
        whole, final_only = {3, 4}, {4}
        rows = [
            {"input_ids": [SYSTEM, USER, ANALYSIS, FINAL], "trained": trained}
            for trained in (whole, whole, final_only)
        ]

        def collate(features):
            ids = [PAD, *features[0]["input_ids"], PAD]
            return {
                "input_ids": Column(ids),
                "labels": Column(labels_from(ids, features[0]["trained"])),
                "attention_mask": Column([0, 1, 1, 1, 1, 0]),
            }

        reports = inspect_collated_rows(PieceTokenizer(), collate, rows)
        self.assertEqual(len(reports), 3)
        self.assertEqual(reports[0].spans[0].text, PIECES[ANALYSIS] + PIECES[FINAL])
        faults = collect_faults(reports, ("analysis+final",))
        self.assertEqual(len(faults), 1, faults)
        self.assertTrue(faults[0].startswith("row 2 span 0: an earlier segment of the same turn carries no loss"))
        lines = format_reports(reports, print_rows=2)
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("row 0 span 0 [analysis+final] tokens 2:4 "))
        self.assertTrue(lines[1].startswith("row 1 span 0 [analysis+final] tokens 2:4 "))
        self.assertEqual(lines[2], "3 rows, 3 documents, trained spans by shape: {'analysis+final': 2, 'final': 1}")


if __name__ == "__main__":
    unittest.main()
