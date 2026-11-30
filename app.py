"""
Main Streamlit application for height estimation from camera photo.
Reference-object scale method with MediaPipe validation.
"""

import streamlit as st
from PIL import Image
import io

from config import config, REFERENCE_OBJECTS, get_reference_object
from units import Height, UnitSystem, parse_height_input
from estimator import (
    Estimator,
    Point,
    ReferenceMark,
    BodyMark,
    QualityCheck,
    create_reference_mark,
    create_body_mark,
)
from validation import validate_image, get_validator
from camera import (
    create_camera_component,
    render_fallback_camera,
    render_alignment_guide,
    render_camera_help,
    get_frame_holder,
)


# Page config
st.set_page_config(
    page_title="Height Estimator",
    page_icon="📏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for alignment guide overlay
st.markdown("""
<style>
.alignment-container {
    position: relative;
    display: inline-block;
    max-width: 100%;
}
.alignment-guide {
    position: absolute;
    top: 5%;
    left: 50%;
    transform: translateX(-50%);
    width: 30%;
    height: 90%;
    border: 3px solid #00ff00;
    border-radius: 20px;
    box-sizing: border-box;
    pointer-events: none;
    background: linear-gradient(
        to bottom,
        rgba(0, 255, 0, 0.08) 0%,
        rgba(0, 255, 0, 0.03) 50%,
        rgba(0, 255, 0, 0.08) 100%
    );
}
.guide-head {
    position: absolute;
    top: 2%;
    left: 50%;
    transform: translateX(-50%);
    width: 60%;
    height: 12%;
    border: 2px dashed #00ff00;
    border-radius: 50%;
    box-sizing: border-box;
    pointer-events: none;
}
.guide-feet {
    position: absolute;
    bottom: 2%;
    left: 50%;
    transform: translateX(-50%);
    width: 40%;
    height: 8%;
    border: 2px dashed #00ff00;
    border-radius: 10px;
    box-sizing: border-box;
    pointer-events: none;
}
.guide-reference {
    position: absolute;
    bottom: 12%;
    left: 50%;
    transform: translateX(-50%);
    width: 50%;
    height: 6%;
    border: 2px dotted #ffff00;
    border-radius: 4px;
    box-sizing: border-box;
    pointer-events: none;
}
.guide-label {
    position: absolute;
    color: #00ff00;
    font-size: 11px;
    font-weight: 600;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.8);
    pointer-events: none;
    white-space: nowrap;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.label-head { top: 1%; left: 50%; transform: translateX(-50%); }
.label-feet { bottom: 1%; left: 50%; transform: translateX(-50%); }
.label-ref { bottom: 11%; left: 50%; transform: translateX(-50%); color: #ffff00; }
.stImage > img { max-width: 100%; height: auto; }
</style>
""", unsafe_allow_html=True)


# Session state initialization
def init_session_state():
    defaults = {
        "step": "home",
        "captured_image": None,
        "camera_facing": "environment",
        "reference_key": "iso_card",
        "reference_use_width": True,
        "unit_system": config.default_units,
        "ref_point1": None,
        "ref_point2": None,
        "crown_point": None,
        "sole_point": None,
        "estimation_result": None,
        "validation_result": None,
        "show_overlay": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_session():
    """Reset to home state."""
    keys_to_clear = [
        "captured_image", "ref_point1", "ref_point2",
        "crown_point", "sole_point", "estimation_result",
        "validation_result",
    ]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    st.session_state.step = "home"


# ============================================================
# STEP 1: HOME / INSTRUCTIONS
# ============================================================
def render_home():
    st.title("📏 Height Estimator")
    st.caption("Reference-based height estimation from a camera photo")

    st.markdown("""
    ### How it works
    Place a **known-size object** (credit card, A4 paper) on the floor at your feet against the wall.
    The app measures the object in pixels, computes a scale, and applies it to your body height in the same photo.
    """)

    with st.expander("📋 **Photo Requirements** (read before starting)", expanded=True):
        st.markdown("""
        | Requirement | Why it matters |
        |---|---|
        | **Stand against a wall** | Reference object and body must be in the same depth plane |
        | **Place reference at foot level** | Card/paper flat on floor, touching the wall |
        | **Full body in frame** | Head to feet visible with margins |
        | **Camera level** | Tilted camera distorts vertical scale |
        | **Stand upright** | Slouching or leaning reduces accuracy |
        | **Barefoot or thin socks** | Shoes add 1–4 cm |
        | **Good lighting** | Shadows confuse pose detection |
        | **Plain background** | Clutter reduces pose detection quality |
        """)

    with st.expander("📐 **Reference Objects**", expanded=False):
        for key, ref in REFERENCE_OBJECTS.items():
            st.markdown(f"""
            **{ref.name}** — {ref.width_mm:.1f} × {ref.height_mm:.1f} mm
            > {ref.description}
            """)

    with st.expander("⚠️ **Limitations & Error Sources**", expanded=False):
        st.markdown("""
        - **Perspective distortion**: Camera not perfectly level → vertical scale error
        - **Reference not coplanar**: Card not flat against wall at foot level → scale error
        - **Camera tilt**: Even 5° tilt causes ~0.4% height error
        - **Click precision**: 1-pixel error on reference ≈ 1–2 mm height error
        - **Footwear**: Shoes add 10–40 mm
        - **Posture**: Slouching reduces measured height by 10–30 mm
        - **No crown landmark**: MediaPipe has no "top of head" point; you must click it manually
        """)

    st.divider()

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🎬 Start Camera", type="primary", use_container_width=True):
            st.session_state.step = "camera"
            st.rerun()


# ============================================================
# STEP 2: CAMERA SELECTION & CAPTURE
# ============================================================
def render_camera():
    st.title("📷 Camera Capture")
    st.caption("Align your body in the green guide. Place reference object at feet (yellow line).")

    # Camera selection
    col1, col2 = st.columns([3, 1])
    with col1:
        facing = st.radio(
            "Camera",
            options=["environment", "user"],
            format_func=lambda x: "📷 Rear (default)" if x == "environment" else "🤳 Front",
            horizontal=True,
            index=0 if st.session_state.camera_facing == "environment" else 1,
            key="camera_facing_radio",
        )
        st.session_state.camera_facing = facing
    with col2:
        if st.button("↩️ Back", use_container_width=True):
            st.session_state.step = "home"
            st.rerun()

    render_camera_help()

    # Try WebRTC camera first
    try:
        is_active, captured = create_camera_component(
            key="main_camera",
            facing_mode=st.session_state.camera_facing,
        )

        if captured:
            st.session_state.captured_image = captured
            st.session_state.step = "review"
            st.rerun()

        if not is_active:
            st.info("Camera not active. Trying fallback...")
            fallback_image = render_fallback_camera("fallback")
            if fallback_image:
                st.session_state.captured_image = fallback_image
                st.session_state.step = "review"
                st.rerun()

    except Exception as e:
        st.warning(f"WebRTC camera unavailable: {e}")
        fallback_image = render_fallback_camera("fallback")
        if fallback_image:
            st.session_state.captured_image = fallback_image
            st.session_state.step = "review"
            st.rerun()


# ============================================================
# STEP 3: REVIEW & RETAK
# ============================================================
def render_review():
    st.title("🖼️ Review Capture")
    st.caption("Check the photo. Retake if body is cropped, blurry, or reference not visible.")

    image = st.session_state.captured_image
    if image is None:
        st.error("No image captured.")
        if st.button("🔄 Retake"):
            st.session_state.step = "camera"
            st.rerun()
        return

    # Display image
    st.image(image, caption="Captured photo", use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 Retake", use_container_width=True):
            st.session_state.captured_image = None
            st.session_state.step = "camera"
            st.rerun()
    with col2:
        if st.button("✅ Use This Photo", type="primary", use_container_width=True):
            # Run validation
            with st.spinner("Analyzing image..."):
                validation = validate_image(image)
                st.session_state.validation_result = validation
            st.session_state.step = "mark"
            st.rerun()
    with col3:
        # Download button
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        st.download_button(
            "💾 Download",
            data=buf.getvalue(),
            file_name="height_capture.jpg",
            mime="image/jpeg",
            use_container_width=True,
        )

    # Show validation preview
    if st.session_state.get("validation_result"):
        val = st.session_state.validation_result
        with st.expander("🔍 Pose Detection Preview", expanded=False):
            if val.pose_detected:
                st.success("Person detected ✓")
            else:
                st.warning("No person detected — you can still proceed but accuracy may suffer")
            for check in val.checks:
                icon = "✅" if check.passed else ("⚠️" if check.severity == "warning" else "❌")
                st.write(f"{icon} {check.message}")


# ============================================================
# STEP 4: MARK POINTS
# ============================================================
def render_mark():
    st.title("📍 Mark Reference Points")
    st.caption("Click 4 points in order: **Reference 1** → **Reference 2** → **Crown of Head** → **Sole of Foot**")

    image = st.session_state.captured_image
    if image is None:
        st.error("No image available.")
        return

    # Reference object selector
    ref_key = st.selectbox(
        "Reference Object",
        options=list(REFERENCE_OBJECTS.keys()),
        format_func=lambda k: REFERENCE_OBJECTS[k].name,
        index=list(REFERENCE_OBJECTS.keys()).index(st.session_state.reference_key),
        key="ref_select",
    )
    st.session_state.reference_key = ref_key

    ref_obj = get_reference_object(ref_key)
    use_width = st.radio(
        "Measure which dimension?",
        options=["Width (horizontal)", "Height (vertical)"],
        horizontal=True,
        index=0,
        key="ref_dim_radio",
    )
    st.session_state.reference_use_width = (use_width == "Width (horizontal)")

    known_length = ref_obj.width_mm if st.session_state.reference_use_width else ref_obj.height_mm
    st.info(f"Using {ref_obj.name}: **{known_length:.1f} mm** ({'width' if st.session_state.reference_use_width else 'height'})")

    # Image coordinate picker using streamlit-image-coordinates
    try:
        from streamlit_image_coordinates import streamlit_image_coordinates
    except ImportError:
        st.error("`streamlit-image-coordinates` not installed. Run: `pip install streamlit-image-coordinates`")
        return

    # Instructions
    st.markdown("""
    **Click in this order:**
    1. 🟦 **Reference point 1** — one end of the reference object (e.g., left edge of card)
    2. 🟦 **Reference point 2** — other end (e.g., right edge of card)
    3. 🔴 **Crown of head** — topmost point of head (not hair)
    4. 🟢 **Sole of foot** — bottom of heel (or toe if heel not visible)
    """)

    # Current points display
    points_filled = sum(1 for p in [
        st.session_state.ref_point1, st.session_state.ref_point2,
        st.session_state.crown_point, st.session_state.sole_point
    ] if p is not None)

    col1, col2 = st.columns([3, 1])
    with col1:
        # Display image with click handler
        clicked = streamlit_image_coordinates(
            image,
            key="image_coord_picker",
        )
    with col2:
        st.write("**Points marked:**")
        labels = [
            ("Ref 1", st.session_state.ref_point1, "🟦"),
            ("Ref 2", st.session_state.ref_point2, "🟦"),
            ("Crown", st.session_state.crown_point, "🔴"),
            ("Sole", st.session_state.sole_point, "🟢"),
        ]
        for label, point, icon in labels:
            if point:
                st.write(f"{icon} {label}: ({point['x']:.0f}, {point['y']:.0f})")
            else:
                st.write(f"{icon} {label}: —")

    # Handle click
    if clicked:
        x, y = clicked["x"], clicked["y"]
        point = Point(x=float(x), y=float(y))

        # Assign to next empty slot
        if st.session_state.ref_point1 is None:
            st.session_state.ref_point1 = point
            st.success("Reference point 1 set. Click reference point 2.")
        elif st.session_state.ref_point2 is None:
            st.session_state.ref_point2 = point
            st.success("Reference point 2 set. Click crown of head.")
        elif st.session_state.crown_point is None:
            st.session_state.crown_point = point
            st.success("Crown set. Click sole of foot.")
        elif st.session_state.sole_point is None:
            st.session_state.sole_point = point
            st.success("All points set! Proceed to result.")
        else:
            # All filled - allow re-marking by clearing
            st.info("All points filled. Clear to re-mark.")

        st.rerun()

    # Clear button
    if points_filled > 0:
        if st.button("🗑️ Clear All Points", use_container_width=True):
            st.session_state.ref_point1 = None
            st.session_state.ref_point2 = None
            st.session_state.crown_point = None
            st.session_state.sole_point = None
            st.rerun()

    # Proceed button
    if points_filled == 4:
        st.divider()
        if st.button("📊 Calculate Height", type="primary", use_container_width=True):
            st.session_state.step = "result"
            st.rerun()

    # Back button
    if st.button("↩️ Back to Review", use_container_width=True):
        st.session_state.step = "review"
        st.rerun()


# ============================================================
# STEP 5: RESULT
# ============================================================
def render_result():
    st.title("📊 Result")

    image = st.session_state.captured_image
    if image is None or st.session_state.estimation_result is None:
        # Compute result if not already done
        if all(p is not None for p in [
            st.session_state.ref_point1, st.session_state.ref_point2,
            st.session_state.crown_point, st.session_state.sole_point
        ]):
            compute_result()
        else:
            st.error("Missing data. Please go back and mark points.")
            return

    result = st.session_state.estimation_result

    # Height display
    col1, col2 = st.columns([2, 1])
    with col1:
        system = UnitSystem(st.session_state.unit_system)
        st.metric(
            label="Estimated Height",
            value=result.format_height(system, precision=1),
            delta=result.format_height(
                UnitSystem.IMPERIAL if system == UnitSystem.METRIC else UnitSystem.METRIC,
                precision=1
            ),
        )
        st.caption(result.label)

    with col2:
        # Unit toggle
        new_system = st.radio(
            "Units",
            options=[UnitSystem.METRIC, UnitSystem.IMPERIAL],
            format_func=lambda s: "Metric (cm/m)" if s == UnitSystem.METRIC else "Imperial (ft/in)",
            horizontal=True,
            index=0 if st.session_state.unit_system == "metric" else 1,
            key="unit_radio_result",
        )
        if new_system.value != st.session_state.unit_system:
            st.session_state.unit_system = new_system.value
            st.rerun()

    # Quality report
    st.divider()
    st.subheader("🔍 Quality Assessment")

    quality = result.quality
    rating_colors = {"good": "🟢", "fair": "🟡", "poor": "🔴"}
    st.write(f"**Overall Rating:** {rating_colors[quality.rating]} {quality.rating.upper()}")

    # Show failed checks prominently
    failed = quality.failed_checks
    if failed:
        st.warning("**Issues found:**")
        for check in failed:
            icon = "❌" if check.severity == "error" else "⚠️"
            st.write(f"{icon} {check.message}")
    else:
        st.success("All critical checks passed.")

    with st.expander("All Quality Checks", expanded=False):
        for check in quality.checks:
            icon = "✅" if check.passed else ("⚠️" if check.severity == "warning" else "❌")
            st.write(f"{icon} **{check.name}**: {check.message}")

    # Technical details
    with st.expander("📐 Technical Details", expanded=False):
        st.write(f"**Reference used:** {result.reference_used.name}")
        st.write(f"**Scale:** {result.scale_mm_per_pixel:.4f} mm/pixel")
        st.write(f"**Reference pixel length:** {result.reference_pixel_length:.1f} px")
        st.write(f"**Body pixel height:** {result.body_pixel_height:.1f} px")
        st.write(f"**Image size:** {image.width} × {image.height} px")

    # Limitations reminder
    st.divider()
    st.error("""
    **⚠️ This is a reference-based estimate, not a validated measurement.**

    Main error sources:
    - Perspective distortion from camera tilt
    - Reference object not perfectly coplanar with body
    - Click precision (±1–2 px ≈ ±1–4 mm)
    - Footwear and posture not accounted for
    - No ground-truth validation performed

    For medical/official use, use a stadiometer.
    """)

    # Actions
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 Retake Photo", use_container_width=True):
            reset_session()
            st.rerun()
    with col2:
        if st.button("📍 Re-mark Points", use_container_width=True):
            st.session_state.ref_point1 = None
            st.session_state.ref_point2 = None
            st.session_state.crown_point = None
            st.session_state.sole_point = None
            st.session_state.estimation_result = None
            st.session_state.step = "mark"
            st.rerun()
    with col3:
        # Save result as text
        result_text = f"""Height Estimation Result
Estimated: {result.format_detailed(UnitSystem(st.session_state.unit_system))}
Reference: {result.reference_used.name}
Quality: {quality.rating}
Scale: {result.scale_mm_per_pixel:.4f} mm/px
Label: {result.label}
"""
        st.download_button(
            "💾 Save Result",
            data=result_text,
            file_name="height_result.txt",
            mime="text/plain",
            use_container_width=True,
        )


def compute_result():
    """Compute height estimation from marked points."""
    ref_point1 = st.session_state.ref_point1
    ref_point2 = st.session_state.ref_point2
    crown_point = st.session_state.crown_point
    sole_point = st.session_state.sole_point

    # Create marks
    ref_mark = create_reference_mark(
        ref_point1, ref_point2,
        reference_key=st.session_state.reference_key,
        use_width=st.session_state.reference_use_width,
    )
    body_mark = create_body_mark(crown_point, sole_point)

    # Get pose checks from validation
    pose_checks = []
    if st.session_state.validation_result:
        pose_checks = list(st.session_state.validation_result.checks)

    # Estimate
    estimator = Estimator(reference_key=st.session_state.reference_key)
    result = estimator.estimate(ref_mark, body_mark, pose_checks)

    st.session_state.estimation_result = result


# ============================================================
# MAIN APP ROUTER
# ============================================================
def main():
    init_session_state()

    # Sidebar
    with st.sidebar:
        st.title("📏 Height Estimator")
        st.caption("v1.0.0")

        st.divider()
        st.write(f"**Step:** {st.session_state.step}")
        if st.session_state.captured_image:
            st.write("✅ Photo captured")
        if st.session_state.ref_point1:
            st.write("✅ Reference points set")
        if st.session_state.crown_point:
            st.write("✅ Body points set")
        if st.session_state.estimation_result:
            st.write("✅ Height calculated")

        st.divider()
        if st.button("🔄 Start Over", use_container_width=True):
            reset_session()
            st.rerun()

        st.divider()
        st.markdown("""
        **Privacy:** Images stay in session memory only.
        No disk writes or uploads unless enabled in config.

        **Method:** Reference-object scale (not AI guess).
        MediaPipe used for validation only.
        """)

    # Route to step
    if st.session_state.step == "home":
        render_home()
    elif st.session_state.step == "camera":
        render_camera()
    elif st.session_state.step == "review":
        render_review()
    elif st.session_state.step == "mark":
        render_mark()
    elif st.session_state.step == "result":
        render_result()


if __name__ == "__main__":
    main()