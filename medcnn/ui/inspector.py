"""Model Inspector page."""

import pandas as pd
import streamlit as st

from ..workbench import predict_image
from .common import _select_image


def render_model_inspector(model, spec, dataset, layer_info, predict_image_fn=predict_image):
    st.subheader("Model Inspector")
    st.write(f"**Model:** {spec.name}  |  **Factory:** `{spec.factory}`  |  **Classes:** {', '.join(spec.class_names)}")
    st.write(f"**Input:** {spec.input_channels} × {spec.input_size[0]} × {spec.input_size[1]}  |  **Checkpoint:** `{spec.checkpoint.name}`")
    table = pd.DataFrame([
        {
            "layer": name,
            "channels": info["shape"][1],
            "height": info["shape"][2],
            "width": info["shape"][3],
            "calls": info["calls"],
            "editable": info["editable"],
        }
        for name, info in layer_info.items()
    ])
    st.dataframe(table, hide_index=True, width="stretch")
    if any(not info["editable"] for info in layer_info.values()):
        st.info("Modules with more than 1 call per forward pass are read-only because editing a reused module would modify every invocation ambiguously.")
    with st.expander("Module structure"):
        st.code(str(model))
    image_id, _original, image = _select_image(spec, "inspector", dataset=dataset)
    scores = predict_image_fn(model, image, spec)
    st.write(f"Prediction from **{image_id}**")
    st.bar_chart(pd.DataFrame({"probability": scores}, index=spec.class_names))
    st.download_button(
        "Prediction CSV",
        pd.DataFrame({"class": spec.class_names, "probability": scores}).to_csv(index=False),
        "prediction.csv",
    )
