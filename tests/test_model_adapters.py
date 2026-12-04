import unittest

from scripts.prepare_model_datasets import yolo_bbox, coco_bbox


class TestModelAdapters(unittest.TestCase):

    def test_yolo_bbox_normalization(self):
        result = yolo_bbox([0, 0, 960, 540], 960, 540)
        self.assertEqual(result, (0.5, 0.5, 1.0, 1.0))

    def test_yolo_bbox_partial_region(self):
        result = yolo_bbox([0, 0, 480, 270], 960, 540)
        self.assertEqual(result, (0.25, 0.25, 0.5, 0.5))

    def test_coco_bbox_conversion(self):
        self.assertEqual(
            coco_bbox([10, 20, 50, 80], 960, 540),
            [10.0, 20.0, 40.0, 60.0],
        )

    def test_invalid_bbox_rejected(self):
        with self.assertRaises(ValueError):
            yolo_bbox([10, 10, 10, 20], 960, 540)


if __name__ == "__main__":
    unittest.main()
