import unittest

from vision_lab.data.brackish import (
    CLASS_TO_ID,
    clip_bbox,
    validate_bbox,
)


class TestBrackishAnnotations(unittest.TestCase):
    def test_class_ids_are_zero_based(self):
        self.assertEqual(CLASS_TO_ID["fish"], 0)
        self.assertEqual(CLASS_TO_ID["starfish"], 5)

    def test_valid_box(self):
        self.assertEqual(validate_bbox((10, 20, 100, 120)), [])

    def test_out_of_bounds_box_is_flagged(self):
        self.assertIn(
            "exceeds_image_boundary",
            validate_bbox((10, 500, 100, 552)),
        )

    def test_clipping_preserves_valid_box(self):
        box = (10, 20, 100, 120)
        clipped, changed = clip_bbox(box)
        self.assertEqual(clipped, box)
        self.assertFalse(changed)

    def test_clipping_returns_boundary_limited_box(self):
        clipped, changed = clip_bbox((10, 500, 100, 552))
        self.assertEqual(clipped, (10, 500, 100, 540))
        self.assertTrue(changed)

    def test_fully_outside_box_is_rejected(self):
        clipped, changed = clip_bbox((10, 600, 100, 650))
        self.assertIsNone(clipped)
        self.assertTrue(changed)

    def test_zero_area_box_is_rejected(self):
        clipped, changed = clip_bbox((10, 20, 10, 30))
        self.assertIsNone(clipped)
        self.assertTrue(changed)


if __name__ == "__main__":
    unittest.main()

    def test_coco_xywh_conversion(self):
        from vision_lab.data.brackish import coco_bbox_to_xyxy
        self.assertEqual(
            coco_bbox_to_xyxy([10, 20, 90, 100]),
            (10.0, 20.0, 100.0, 120.0),
        )

    def test_coco_xywh_conversion_rejects_wrong_length(self):
        from vision_lab.data.brackish import coco_bbox_to_xyxy
        with self.assertRaises(ValueError):
            coco_bbox_to_xyxy([10, 20, 30])
