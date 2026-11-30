"""
Camera capture component using streamlit-webrtc for live preview with overlay.
Thread-safe frame holder for captured images.
"""

import threading
from dataclasses import dataclass, field
from typing import Literal, Optional
import av
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
from PIL import Image
import numpy as np


@dataclass
class CameraFrame:
    """Thread-safe container for a captured video frame."""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _frame: Optional[Image.Image] = field(default=None, repr=False)
    _timestamp: float = field(default=0.0, repr=False)

    def set(self, frame: Image.Image, timestamp: float):
        with self._lock:
            self._frame = frame
            self._timestamp = timestamp

    def get(self) -> tuple[Optional[Image.Image], float]:
        with self._lock:
            return self._frame, self._timestamp

    def clear(self):
        with self._lock:
            self._frame = None
            self._timestamp = 0.0


# Global frame holder (persists across reruns via session_state)
def get_frame_holder() -> CameraFrame:
    if "camera_frame_holder" not in st.session_state:
        st.session_state.camera_frame_holder = CameraFrame()
    return st.session_state.camera_frame_holder


# RTC Configuration with STUN servers for NAT traversal
RTC_CONFIG = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
})


class VideoProcessor:
    """Processes video frames for preview and capture."""

    def __init__(self, frame_holder: CameraFrame, mirror: bool = False):
        self.frame_holder = frame_holder
        self.mirror = mirror
        self._capture_requested = False
        self._lock = threading.Lock()

    def request_capture(self):
        with self._lock:
            self._capture_requested = True

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # Convert to PIL Image
        img = frame.to_ndarray(format="rgb24")
        pil_image = Image.fromarray(img)

        # Mirror for front camera (selfie view)
        if self.mirror:
            pil_image = pil_image.transpose(Image.FLIP_LEFT_RIGHT)

        # Store latest frame for capture
        import time
        self.frame_holder.set(pil_image, time.time())

        # Check for capture request
        with self._lock:
            if self._capture_requested:
                self._capture_requested = False
                # In a real implementation, we'd signal capture completion
                # For now, the frame is already stored in frame_holder

        # Return frame for display (with overlay drawn by frontend)
        return av.VideoFrame.from_ndarray(np.array(pil_image), format="rgb24")


def create_camera_component(
    key: str,
    facing_mode: Literal["user", "environment"] = "environment",
    frame_holder: Optional[CameraFrame] = None,
) -> tuple[bool, Optional[Image.Image]]:
    """
    Create a WebRTC camera component with live preview.

    Returns:
        (is_active, captured_frame) - captured_frame is set when user clicks capture
    """
    if frame_holder is None:
        frame_holder = get_frame_holder()

    mirror = (facing_mode == "user")

    # Create the WebRTC streamer
    ctx = webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={
            "video": {
                "facingMode": {"ideal": facing_mode},
                "width": {"ideal": 1280},
                "height": {"ideal": 720},
            },
            "audio": False,
        },
        video_processor_factory=lambda: VideoProcessor(frame_holder, mirror=mirror),
        async_processing=True,
        desired_playing_state=True,
    )

    # Check if stream is active
    is_active = ctx.state.playing if ctx.state else False

    # Capture button logic
    captured_frame = None
    if is_active and ctx.video_processor:
        if st.button("Capture Photo", key=f"{key}_capture", type="primary", use_container_width=True):
            ctx.video_processor.request_capture()
            # Give it a moment to process
            import time
            time.sleep(0.1)
            frame, _ = frame_holder.get()
            if frame:
                captured_frame = frame
                st.success("Photo captured! Review below.")
            else:
                st.error("Failed to capture frame. Try again.")

    return is_active, captured_frame


def render_fallback_camera(key: str) -> Optional[Image.Image]:
    """
    Fallback camera input using st.camera_input or file upload.
    No camera selection or overlay available.
    """
    st.warning(
        "⚠️ **Fallback Mode**: Camera selection and alignment overlay are not available. "
        "For best results, use the WebRTC camera above (requires HTTPS on mobile)."
    )

    tab1, tab2 = st.tabs(["Camera Input", "Upload Image"])

    with tab1:
        camera_input = st.camera_input("Take a photo", key=f"{key}_camera_input")
        if camera_input:
            return Image.open(camera_input)

    with tab2:
        uploaded = st.file_uploader(
            "Upload a photo",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"{key}_upload",
        )
        if uploaded:
            return Image.open(uploaded)

    return None


def render_alignment_guide() -> str:
    """Return HTML/CSS for the alignment guide overlay."""
    return """
    <style>
    .alignment-overlay {
        position: relative;
        display: inline-block;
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
            rgba(0, 255, 0, 0.1) 0%,
            rgba(0, 255, 0, 0.05) 50%,
            rgba(0, 255, 0, 0.1) 100%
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
        font-size: 12px;
        font-weight: bold;
        text-shadow: 1px 1px 2px black;
        pointer-events: none;
        white-space: nowrap;
    }
    .label-head { top: 1%; left: 50%; transform: translateX(-50%); }
    .label-feet { bottom: 1%; left: 50%; transform: translateX(-50%); }
    .label-ref { bottom: 11%; left: 50%; transform: translateX(-50%); color: #ffff00; }
    </style>
    <div class="alignment-overlay">
        <div class="alignment-guide">
            <div class="guide-head"></div>
            <div class="guide-feet"></div>
            <div class="guide-reference"></div>
            <div class="guide-label label-head">HEAD</div>
            <div class="guide-label label-feet">FEET</div>
            <div class="guide-label label-ref">REFERENCE (card at feet)</div>
        </div>
    </div>
    """


def check_https_or_localhost() -> tuple[bool, str]:
    """
    Check if the current context supports camera access.
    Returns (is_secure, message).
    """
    # In Streamlit, we can't directly check the page URL from Python.
    # This is a placeholder for documentation purposes.
    # The actual check happens in the browser via JavaScript.
    return True, ""


def render_camera_help():
    """Render help text for camera access requirements."""
    with st.expander("📷 Camera Access Requirements", expanded=False):
        st.markdown("""
        **For camera to work:**
        - **HTTPS required** on mobile devices (iOS Safari, Android Chrome)
        - **Localhost** works on desktop without HTTPS
        - **To test on phone:**
          1. Run `streamlit run app.py --server.port 8501`
          2. Use a tunnel: `ngrok http 8501` or `cloudflared tunnel --url http://localhost:8501`
          3. Or generate local TLS cert: `mkcert localhost` and run with `--server.sslCertFile` / `--server.sslKeyFile`

        **Camera selection notes:**
        - `facingMode: "environment"` requests rear camera (default)
        - `facingMode: "user"` requests front camera
        - This is a **hint**, not a guarantee — browser/OS decides
        - Desktop browsers usually expose only one camera
        - iOS Safari may ignore facingMode or require user gesture

        **Privacy:**
        - Images stay in browser memory only (session_state)
        - No disk writes or uploads unless explicitly enabled in settings
        - If Streamlit server is remote, frames are streamed to that server
        """)


# JavaScript injection for overlay drawing (alternative approach)
CAMERA_JS = """
<script>
function drawAlignmentGuide(videoElement, canvasElement) {
    const ctx = canvasElement.getContext('2d');
    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;

    function draw() {
        if (videoElement.paused || videoElement.ended) return;

        ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);
        ctx.drawImage(videoElement, 0, 0);

        // Draw alignment guide
        const w = canvasElement.width;
        const h = canvasElement.height;
        const guideW = w * 0.3;
        const guideH = h * 0.9;
        const guideX = (w - guideW) / 2;
        const guideY = h * 0.05;

        // Main guide
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.roundRect(guideX, guideY, guideW, guideH, 20);
        ctx.stroke();

        // Head circle
        const headR = guideW * 0.3;
        const headX = w / 2;
        const headY = guideY + headR + 10;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.arc(headX, headY, headR, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.setLineDash([]);

        // Feet line
        const feetY = guideY + guideH - 10;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(w / 2 - guideW * 0.2, feetY);
        ctx.lineTo(w / 2 + guideW * 0.2, feetY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Reference line
        const refY = feetY + 30;
        ctx.strokeStyle = '#ffff00';
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(w / 2 - guideW * 0.25, refY);
        ctx.lineTo(w / 2 + guideW * 0.25, refY);
        ctx.stroke();
        ctx.setLineDash([]);

        requestAnimationFrame(draw);
    }
    draw();
}
</script>
"""