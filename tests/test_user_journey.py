"""Iteration 3 workflow and Streamlit interaction checks."""
import io
import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from user_journey import (  # noqa: E402
    CLINICAL_MODALITIES,
    clinical_feature_definitions,
    conversation_context,
    image_model_supported,
    image_quality_suitable_for_cnn,
    image_feedback,
    inspect_image,
    predict_clinical_measurements,
    questionnaire_summary,
    validate_clinical_measurements,
)


def encoded_image(size=(320, 300), fmt="JPEG", color=(120, 70, 60)):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format=fmt)
    return stream.getvalue()


class ImageWorkflowTests(unittest.TestCase):
    def test_upload_image_validation_and_exploratory_statistic(self):
        result = inspect_image(encoded_image())
        self.assertEqual((result["width"], result["height"]), (320, 300))
        self.assertEqual(result["format"], "JPEG")
        self.assertTrue(0.0 <= result["red_dominant_fraction"] <= 1.0)
        feedback = image_feedback(result, "personal_photo")
        self.assertIn("No trained image model is compatible", feedback["status"])
        self.assertIn("not clinical measurements", feedback["scope"])

    def test_invalid_and_too_small_images_are_rejected(self):
        with self.assertRaises(ValueError):
            inspect_image(b"not an image")
        with self.assertRaises(ValueError):
            inspect_image(encoded_image((32, 32)))

    def test_cnn_gate_excludes_phone_and_camera_photos(self):
        for source in ("personal_photo", "camera_photo"):
            self.assertFalse(image_model_supported(source, True, "Ocular_Redness"))
        self.assertFalse(image_model_supported("clinical_upload", False, "Ocular_Redness"))
        self.assertFalse(image_model_supported("clinical_upload", True, "phone_photo"))
        self.assertTrue(image_model_supported("clinical_upload", True, CLINICAL_MODALITIES[0]))
        self.assertTrue(image_quality_suitable_for_cnn(["320 × 300 pixels", "format: JPEG", "basic size and exposure checks passed"]))
        self.assertFalse(image_quality_suitable_for_cnn(["low resolution for detailed image interpretation"]))


class ClinicalWorkflowTests(unittest.TestCase):
    def test_exact_features_and_complete_in_range_measurements(self):
        definitions = clinical_feature_definitions()
        values = {
            name: (0.2 if name == "Tear_Meniscus_Height_mm" else
                   1.0 if name.startswith("Redness_") else
                   300.0 if name.startswith("Tear_Osmolarity_") else 20.0)
            for name, _ in definitions
        }
        valid, issues = validate_clinical_measurements(values)
        self.assertTrue(valid, issues)
        self.assertEqual(len(values), 8)

    def test_missing_or_out_of_domain_measurements_do_not_proceed(self):
        valid, issues = validate_clinical_measurements({})
        self.assertFalse(valid)
        self.assertEqual(len(issues), 8)
        values = {name: 1.0 for name, _ in clinical_feature_definitions()}
        values["Tear_Meniscus_Height_mm"] = "I don't know"
        valid, issues = validate_clinical_measurements(values)
        self.assertFalse(valid)
        self.assertTrue(any("required" in item for item in issues))

    def test_clinical_model_returns_labeled_research_output_for_valid_inputs(self):
        values = {
            name: (0.2 if name == "Tear_Meniscus_Height_mm" else
                   1.0 if name.startswith("Redness_") else
                   300.0 if name.startswith("Tear_Osmolarity_") else 20.0)
            for name, _ in clinical_feature_definitions()
        }
        output = predict_clinical_measurements(values)
        self.assertIn(output["predicted_label"], (0, 1))
        self.assertTrue(0.0 <= output["ded_class_score"] <= 1.0)
        self.assertFalse(output["is_diagnostic"])
        self.assertEqual(output["training_participants"], 99)


class ContextWorkflowTests(unittest.TestCase):
    def test_context_keeps_reported_answers_and_model_output_labeled(self):
        questionnaire = {"screen_time_hours": 8.0, "symptoms": ["Burning"]}
        model = {"model": "test baseline", "predicted_label": 1, "ded_class_score": 0.7}
        query, note = conversation_context("What about treatment?", [], questionnaire, model, None)
        self.assertIn("8.0", query)
        self.assertIn("Self-reported", note)
        self.assertIn("not medical facts", note)
        self.assertIn("What about treatment?", query)
        self.assertIn("Self-reported", questionnaire_summary(questionnaire))


class StreamlitJourneyTests(unittest.TestCase):
    def test_upload_questionnaire_and_cited_chat_flow(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.file_uploader), 1)
        self.assertTrue(any("I don't know" in str(control.options) for control in app.selectbox))
        self.assertTrue(any("B. Optional clinical measurements" in item.value for item in app.header))

        app.file_uploader[0].upload("eye.jpg", encoded_image(), "image/jpeg")
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Readable JPEG" in item.value for item in app.success))
        self.assertTrue(any("No trained image model is compatible" in item.value for item in app.info))
        self.assertTrue(any("Image summary: average brightness" in item.value for item in app.markdown))

        app.number_input[0].set_value(8.0)
        next(button for button in app.button if button.label == "Save self-reported responses").click()
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Self-reported by the user" in item.value for item in app.markdown))

        measured = {
            "Blinking_Frequency": 20.0,
            "Tear_Meniscus_Height_mm": 0.2,
            "Redness_Bulbar_Temporal": 1.0,
            "Redness_Bulbar_Nasal": 1.0,
            "Redness_Limbal_Temporal": 1.0,
            "Redness_Limbal_Nasal": 1.0,
            "Tear_Osmolarity_Right": 300.0,
            "Tear_Osmolarity_Left": 300.0,
        }
        for control in app.number_input:
            for feature, value in measured.items():
                if control.label.startswith(feature + ":") or control.label.startswith(feature + " "):
                    control.set_value(value)
        next(button for button in app.button if button.label == "Run clinical research baseline").click()
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Exploratory clinical-model output" in item.value for item in app.subheader))

        app.chat_input[0].set_value("Which tests are used in a clinical dry eye assessment?")
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("medlineplus.gov/ency/article/000426.htm" in item.value for item in app.markdown))

        app.chat_input[0].set_value("How is the Schirmer test performed?")
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(sum(message["role"] == "user" for message in app.session_state["chat_messages"]), 2)

        app.chat_input[0].set_value("How many hours of screen time cause dry eye in an individual?")
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        last_answer = app.session_state["chat_messages"][-1]
        self.assertTrue(last_answer["abstained"])
        self.assertEqual(last_answer["citations"], [])

        app.radio[0].set_value("Capture with camera")
        app.run(timeout=90)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.get("camera_input")), 1)


if __name__ == "__main__":
    unittest.main()
