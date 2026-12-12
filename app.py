from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from rag_core import all_chunks, answer, retrieve  # noqa: E402
from user_journey import (  # noqa: E402
    CLINICAL_MODALITIES,
    clinical_feature_definitions,
    clinical_training_ranges,
    conversation_context,
    image_model_supported,
    image_quality_suitable_for_cnn,
    image_feedback,
    inspect_image,
    predict_clinical_image,
    predict_clinical_measurements,
    questionnaire_summary,
    validate_clinical_measurements,
)


@st.cache_data(show_spinner=False)
def cached_chunks(strategy: str):
    return all_chunks(strategy)


def clear_image_state():
    st.session_state.image_payload = None
    st.session_state.image_meta = None
    st.session_state.image_prediction = None
    if "image_upload" in st.session_state:
        st.session_state.image_upload = None
    if "camera_capture" in st.session_state:
        st.session_state.camera_capture = None


st.set_page_config(page_title="Dry Eye Detection — Research Demo", page_icon="👁️", layout="wide")
st.title("👁️ Dry Eye Detection — Research Demonstration")
st.caption("Separate image checks, user-reported context, exploratory models, and cited public evidence")
st.warning(
    "Research prototype only. It cannot diagnose dry-eye disease or recommend personal treatment. "
    "Do not use model scores to delay care. Seek an eye-care professional for persistent symptoms, pain, light sensitivity, or vision changes."
)

for key, default in {
    "image_payload": None,
    "image_meta": None,
    "questionnaire": {},
    "clinical_measurements": {},
    "clinical_prediction": None,
    "image_prediction": None,
    "chat_messages": [],
    "last_rag_evidence": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

image_tab, questionnaire_tab, model_tab, chat_tab, summary_tab = st.tabs(
    ["1 · Image", "2 · Questionnaire (A)", "3 · Optional measurements (B)", "4 · Evidence chat", "5 · Summary"]
)

with image_tab:
    st.header("Image upload or camera capture")
    st.write("Images are kept in app-session memory for analysis and are not written to project files.")
    input_method = st.radio("Choose image source", ["Upload a file", "Capture with camera"], horizontal=True)
    uploaded_bytes = None
    image_source = None
    modality = None
    confirmed_clinical = False

    if input_method == "Capture with camera":
        captured = st.camera_input("Take a picture of an eye", key="camera_capture")
        if captured is not None:
            uploaded_bytes = captured.getvalue()
            image_source = "camera_photo"
            st.caption("Camera captures are treated as ordinary personal photos. The clinical CNN is not run on them.")
    else:
        uploaded = st.file_uploader("Choose JPEG, PNG, or WebP", type=["jpg", "jpeg", "png", "webp"], key="image_upload")
        image_kind = st.radio(
            "What kind of image is this?",
            ["Personal phone/computer photo", "Standardized clinical eye image"],
            horizontal=True,
        )
        if uploaded is not None:
            uploaded_bytes = uploaded.getvalue()
            if image_kind == "Personal phone/computer photo":
                image_source = "personal_photo"
            else:
                image_source = "clinical_upload"
                modality = st.selectbox("Clinical image modality", CLINICAL_MODALITIES)
                confirmed_clinical = st.checkbox(
                    "I confirm this is a standardized clinical image in the selected modality, not an ordinary selfie or phone photo."
                )

    if uploaded_bytes is not None:
        digest = hashlib.sha256(uploaded_bytes).hexdigest()
        try:
            info = inspect_image(uploaded_bytes)
            prior_meta = st.session_state.image_meta or {}
            if (
                prior_meta.get("digest") != digest
                or prior_meta.get("source") != image_source
                or prior_meta.get("modality") != modality
            ):
                st.session_state.image_prediction = None
                st.session_state.image_payload = uploaded_bytes
                st.session_state.image_meta = {
                    "digest": digest,
                    "source": image_source,
                    "modality": modality,
                    "width": info["width"],
                    "height": info["height"],
                    "format": info["format"],
                    "quality_notes": info["quality_notes"],
                    "red_dominant_fraction": info["red_dominant_fraction"],
                    "brightness_mean": info["brightness_mean"],
                    "contrast_std": info["contrast_std"],
                }
            st.image(info["image"], caption="Selected eye image", width=600)
            st.success(f"Readable {info['format']} image · {info['width']} × {info['height']} pixels")
            st.write("Basic image checks: " + "; ".join(info["quality_notes"]) + ".")
            photo_feedback = image_feedback(info, image_source or "unknown")
            st.info(photo_feedback["status"])
            st.write(
                f"Image summary: average brightness {info['brightness_mean']:.1f}/255; "
                f"brightness spread {info['contrast_std']:.1f}; "
                f"red-dominant pixels {info['red_dominant_fraction'] * 100:.2f}%."
            )
            st.metric("Exploratory red-dominant pixel fraction", f"{info['red_dominant_fraction'] * 100:.2f}%")
            st.caption(photo_feedback["scope"])

            if image_source == "clinical_upload":
                st.info(
                    "The saved ResNet-18 was trained on standardized clinical images from the selected modality. "
                    "A user confirmation cannot independently verify acquisition compatibility; its output remains experimental."
                )
                quality_ok = image_quality_suitable_for_cnn(info["quality_notes"])
                supported_input = image_model_supported(image_source, confirmed_clinical, modality or "")
                if not supported_input:
                    st.info("No image-model output: confirm the clinical image type and select a trained modality first.")
                elif not quality_ok:
                    st.warning("No image-model output: the basic resolution/exposure/contrast checks flagged this image.")
                elif st.button("Run research CNN on this clinical image"):
                    try:
                        with st.spinner("Running the five saved CPU-compatible fold models…"):
                            st.session_state.image_prediction = predict_clinical_image(info["image"], modality)
                    except Exception as exc:
                        st.session_state.image_prediction = None
                        st.error(f"Clinical image model is unavailable: {exc}")
            else:
                st.session_state.image_prediction = None

            if st.session_state.image_prediction:
                result = st.session_state.image_prediction
                st.subheader("Experimental clinical-image model output")
                st.write(f"Predicted supplied dataset label: **{ 'DED label' if result['predicted_label'] else 'Control label' }**")
                st.metric("DED-class model score", f"{result['ded_class_score']:.3f}")
                st.caption(
                    (
                        "The saved five-fold ResNet-18 ensemble had internal participant-grouped CV ROC-AUC "
                        f"{math.floor(result['validation_auc'] * 1000) / 1000:.3f}. "
                        if result.get("validation_auc") is not None
                        else "Saved five-fold ResNet-18 ensemble (cross-validation report not found). "
                    )
                    + "This score is not calibrated or clinically validated and is not a diagnosis."
                )
        except ValueError as exc:
            st.session_state.image_prediction = None
            st.session_state.image_payload = None
            st.session_state.image_meta = {"digest": digest, "error": str(exc), "source": image_source}
            st.error(str(exc))
    elif st.session_state.image_meta and "error" in st.session_state.image_meta:
        st.error(st.session_state.image_meta["error"])

    st.button("Clear selected image", on_click=clear_image_state)

with questionnaire_tab:
    st.header("A. General user questionnaire")
    st.caption("Every response is user-reported context. Skip any optional question; this is not a validated diagnostic questionnaire.")
    with st.form("questionnaire_form"):
        c1, c2 = st.columns(2)
        with c1:
            screen_time = st.number_input("Daily screen time (hours/day) · optional", min_value=0.0, max_value=24.0, value=None, step=0.5)
            symptoms = st.multiselect("Symptoms you experience · optional", ["Dryness/gritty feeling", "Burning", "Irritation", "Redness", "Light sensitivity", "Blurred vision", "Other", "I don't know / not sure"])
            other_symptom = st.text_input("Describe other symptoms or context · optional")
            frequency = st.selectbox("How often do symptoms occur? · optional", ["Skip", "I don't know", "Rarely", "Some days", "Most days", "Daily", "Constantly"])
            duration = st.selectbox("How long have symptoms been present? · optional", ["Skip", "I don't know", "Less than a week", "1–4 weeks", "1–6 months", "More than 6 months"])
        with c2:
            contact_lenses = st.selectbox("Contact lens use · optional", ["Skip", "I don't know", "No", "Sometimes", "Daily"])
            environment = st.multiselect("Environmental exposure · optional", ["Air conditioning", "Dry or windy air", "Smoke/dust", "Long screen sessions", "I don't know / not sure"])
            sleep_hours = st.number_input("Sleep (hours/night) · optional", min_value=0.0, max_value=24.0, value=None, step=0.5)
        saved = st.form_submit_button("Save self-reported responses")
    if saved:
        st.session_state.questionnaire = {
            "screen_time_hours": screen_time,
            "symptoms": symptoms,
            "other_symptom": other_symptom.strip() or None,
            "symptom_frequency": None if frequency == "Skip" else frequency,
            "symptom_duration": None if duration == "Skip" else duration,
            "contact_lens_use": None if contact_lenses == "Skip" else contact_lenses,
            "environment": environment,
            "sleep_hours": sleep_hours,
        }
        st.success("Responses saved for this session only.")
    current_questionnaire = st.session_state.questionnaire
    st.write(questionnaire_summary(current_questionnaire))
    st.info(
        "Screen time and symptoms are not features in the clinical baseline. They are not sent to that model and are not converted into a disease probability."
    )

with model_tab:
    st.header("B. Optional clinical measurements")
    st.write(
        "Every field is optional. The exploratory baseline accepts exactly eight measured dataset variables, "
        "not the general questionnaire. Use values only if obtained with the relevant clinical procedure and "
        "equipment; do not estimate or substitute. If you do not know a value, leave it blank."
    )
    definitions = clinical_feature_definitions()
    ranges = clinical_training_ranges()
    with st.form("clinical_measurement_form"):
        values = {}
        columns = st.columns(2)
        for i, (name, unit) in enumerate(definitions):
            low, high = ranges[name]
            with columns[i % 2]:
                values[name] = st.number_input(
                    f"{name}: {unit} · optional",
                    min_value=low,
                    max_value=high,
                    value=None,
                    step=1.0 if name.startswith("Tear_Osmolarity") else 0.1,
                    help=f"Measured clinical variable. Observed training range: {low:g}–{high:g}. Leave blank if unknown; out-of-range values are not scored.",
                )
        submitted = st.form_submit_button("Run clinical research baseline")
    if submitted:
        st.session_state.clinical_measurements = values
        valid, issues = validate_clinical_measurements(values)
        if not valid:
            st.session_state.clinical_prediction = None
            st.warning("No clinical-model output: " + " ".join(issues))
        else:
            try:
                st.session_state.clinical_prediction = predict_clinical_measurements(values)
                st.success("Exploratory model output generated from the eight entered clinical measurements.")
            except Exception as exc:
                st.session_state.clinical_prediction = None
                st.error(f"Clinical model unavailable: {exc}")
    prediction = st.session_state.clinical_prediction
    if prediction:
        st.subheader("Exploratory clinical-model output")
        st.write(f"Predicted supplied dataset label: **{ 'DED label' if prediction['predicted_label'] else 'Control label' }**")
        st.metric("DED-class model score", f"{prediction['ded_class_score']:.3f}")
        st.caption(
            "The same random-forest baseline, with median imputation and its saved settings, is refit on all 99 records for this demonstration. "
            + (f"Its internal five-fold ROC-AUC was {math.floor(prediction['validation_auc'] * 1000) / 1000:.3f}; " if prediction.get("validation_auc") is not None else "")
            + "the new input's score is not an externally validated or calibrated risk estimate."
        )
    else:
        st.info("No clinical prediction is shown until all eight measured features are supplied within their observed training ranges.")

with chat_tab:
    st.header("Medical-information evidence chat")
    st.caption("Local retrieval and extractive answers only; no LLM is used. User context can guide retrieval but is not medical evidence.")
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("context_note"):
                with st.expander("User/model context used to guide retrieval (not source evidence)"):
                    st.write(message["context_note"])
            if message.get("citations"):
                st.markdown("**Sources**")
                for citation in message["citations"]:
                    st.markdown(f"[{citation['title']}]({citation['source_url']}) · {citation['section']}")
            if message.get("evidence"):
                with st.expander("Retrieved passages"):
                    for item in message["evidence"]:
                        st.markdown(f"**{item['title']}** · [{item['section']}]({item['source_url']}) · `{item['chunk_id']}`")
                        st.write(item["text"])

    question = st.chat_input("Ask a dry-eye information question or follow-up")
    if question:
        history = list(st.session_state.chat_messages)
        context_query, context_note = conversation_context(
            question,
            history,
            st.session_state.questionnaire,
            st.session_state.clinical_prediction,
            st.session_state.image_prediction,
        )
        chunks = cached_chunks("recursive")
        hits = retrieve(context_query, chunks, "hybrid", 5)
        result = answer(question, hits)
        st.session_state.chat_messages.append({"role": "user", "content": question})
        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "context_note": context_note,
            "citations": result["citations"],
            "evidence": hits,
            "abstained": result["abstained"],
        }
        st.session_state.chat_messages.append(assistant_message)
        st.session_state.last_rag_evidence = assistant_message
        st.rerun()
    if st.button("Clear chat"):
        st.session_state.chat_messages = []
        st.session_state.last_rag_evidence = None
        st.rerun()

with summary_tab:
    st.header("Combined evidence summary")
    st.caption("Each item below retains its source type. No combined diagnostic score is calculated.")
    st.subheader("Image input and analysis")
    meta = st.session_state.image_meta
    if st.session_state.image_payload and meta and "error" not in meta:
        st.image(st.session_state.image_payload, caption="Image held in this session", width=360)
        st.write(f"Image: {meta['format']}, {meta['width']} × {meta['height']} pixels; source type: {meta.get('source', 'unknown')}.")
        st.write("Exploratory red-dominant pixel fraction: %.2f%%." % (100 * meta["red_dominant_fraction"]))
        st.write(
            f"Image-only statistics: average brightness {meta.get('brightness_mean', float('nan')):.1f}/255; "
            f"brightness spread {meta.get('contrast_std', float('nan')):.1f}."
        )
        st.write(image_feedback(meta, meta.get("source", "unknown"))["status"])
        st.write("Basic checks: " + "; ".join(meta["quality_notes"]) + ".")
        if st.session_state.image_prediction:
            st.write("Experimental image-model output:", st.session_state.image_prediction)
        else:
            st.write("Image-model output: none for this input.")
    elif meta and "error" in meta:
        st.error(f"Image was rejected: {meta['error']}")
    else:
        st.write("No image supplied.")

    st.subheader("Self-reported responses")
    st.write(questionnaire_summary(st.session_state.questionnaire))
    st.subheader("Clinical-model output")
    measured_values = st.session_state.clinical_measurements
    entered_measurements = {k: v for k, v in measured_values.items() if v is not None}
    if entered_measurements:
        st.markdown("**Clinician-measured inputs supplied (dataset features)**")
        st.json(entered_measurements)
    st.write(st.session_state.clinical_prediction or "No prediction: valid measured model inputs have not been provided.")
    st.subheader("Retrieved medical evidence")
    evidence = st.session_state.last_rag_evidence
    if evidence:
        st.write("Latest assistant response:", evidence["content"])
        if evidence["citations"]:
            for citation in evidence["citations"]:
                st.markdown(f"[{citation['title']}]({citation['source_url']}) · {citation['section']}")
        else:
            st.write("No source citation was returned; the assistant abstained or found no cited evidence.")
    else:
        st.write("No evidence-chat question has been asked in this session.")
    st.warning("User-reported context and exploratory model scores are not medical facts. Retrieved passages are attributable source text, not personalized diagnosis or treatment advice.")

st.divider()
st.caption(
    "No images or questionnaire responses are written to project files. For personal medical advice, consult an optometrist or ophthalmologist. "
    "Sudden vision loss, severe eye pain, or marked light sensitivity needs urgent medical assessment."
)
