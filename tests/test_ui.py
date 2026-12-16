import unittest
from pathlib import Path

from app.ui import gbif_occurrence_id, observation_credit_text


class ObservationCreditTests(unittest.TestCase):
    def test_extracts_occurrence_id_from_collection_image_name(self):
        image_path = Path("Gavilea_odoratissima_4978374039.jpg")

        self.assertEqual(gbif_occurrence_id(image_path), "4978374039")
        self.assertIn("4978374039", observation_credit_text(image_path))
        self.assertIn("pending metadata import", observation_credit_text(image_path))

    def test_non_numeric_image_names_have_no_occurrence_id(self):
        image_path = Path("homepage_orchid.jpg")

        self.assertIsNone(gbif_occurrence_id(image_path))
        self.assertIn("pending metadata import", observation_credit_text(image_path))
