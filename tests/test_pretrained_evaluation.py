import unittest

from scripts.evaluate_pretrained_brackish import box_iou, evaluate_at_iou


class TestPretrainedEvaluation(unittest.TestCase):
    def test_identical_boxes_have_iou_one(self):
        self.assertAlmostEqual(
            box_iou([0, 0, 10, 10], [[0, 0, 10, 10]])[0],
            1.0,
        )

    def test_non_overlapping_boxes_have_iou_zero(self):
        self.assertAlmostEqual(
            box_iou([0, 0, 10, 10], [[20, 20, 30, 30]])[0],
            0.0,
        )

    def test_perfect_detection_has_full_ap_and_recall(self):
        predictions = {1: [([0, 0, 10, 10], 0.9)]}
        ground_truth = {1: [[0, 0, 10, 10]]}

        self.assertAlmostEqual(
            evaluate_at_iou(predictions, ground_truth, 0.5),
            1.0,
        )
        result = evaluate_at_iou(
            predictions, ground_truth, 0.5, confidence_threshold=0.25
        )
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)

    def test_duplicate_detection_counts_as_false_positive(self):
        predictions = {
            1: [
                ([0, 0, 10, 10], 0.9),
                ([0, 0, 10, 10], 0.8),
            ]
        }
        ground_truth = {1: [[0, 0, 10, 10]]}

        result = evaluate_at_iou(
            predictions, ground_truth, 0.5, confidence_threshold=0.25
        )
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 0)


if __name__ == "__main__":
    unittest.main()
