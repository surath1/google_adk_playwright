import os
from typing import Any, Dict

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def str_to_bool(value: str, *, default: bool = True) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "t", "yes", "y", "on"}


USE_VERTEX_AI = str_to_bool(os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "true"))
CHAT_ENDPOINT = os.getenv("CHATBACKEND_URL", "http://localhost:8090/chat").rstrip("/")


def derive_backend_base_url(chat_url: str) -> str:
    """Extract base URL from chat endpoint URL."""
    path_part = chat_url.split("://", 1)[-1]
    return chat_url.rsplit("/", 1)[0] if "/" in path_part else chat_url.rstrip("/")


BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", derive_backend_base_url(CHAT_ENDPOINT))
PLAYWRIGHT_TEST_AGENT_URL = os.getenv(
    "PLAYWRIGHT_TEST_AGENT_URL", f"{BACKEND_BASE_URL}/playwright/test-agent"
)
PLAYWRIGHT_SCRIPT_AGENT_URL = os.getenv(
    "PLAYWRIGHT_SCRIPT_AGENT_URL", f"{BACKEND_BASE_URL}/playwright/script-agent"
)

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")
st.title("AI Chatbot")
st.caption("Sample chatbot using FastAPI backend and Google Vertex AI Gemini model.")

STATUS_CONFIG = {
    "idle": {
        "label": "Idle",
        "emoji": "⚪",
        "text_color": "#6c757d",
        "background": "rgba(108, 117, 125, 0.12)",
        "progress": 0,
    },
    "in_progress": {
        "label": "In Progress",
        "emoji": "🟡",
        "text_color": "#d99000",
        "background": "rgba(245, 196, 67, 0.18)",
        "progress": 50,
    },
    "success": {
        "label": "Success",
        "emoji": "🟢",
        "text_color": "#1a7f37",
        "background": "rgba(26, 127, 55, 0.16)",
        "progress": 100,
    },
    "failed": {
        "label": "Failed",
        "emoji": "🔴",
        "text_color": "#b42318",
        "background": "rgba(180, 35, 24, 0.16)",
        "progress": 100,
    },
}


def get_status_config(status_key: str) -> Dict[str, Any]:
    """Get status configuration for a given status key."""
    return STATUS_CONFIG.get(
        status_key,
        {
            "label": status_key.replace("_", " ").title(),
            "emoji": "⚪",
            "text_color": "#6c757d",
            "background": "rgba(108, 117, 125, 0.12)",
            "progress": 0,
        },
    )


with st.sidebar:
    st.subheader("Status")
    st.write("Vertex AI: Enabled" if USE_VERTEX_AI else "Vertex AI: Disabled")
    if not USE_VERTEX_AI:
        st.warning("Vertex AI is disabled. Enable GOOGLE_GENAI_USE_VERTEXAI to chat.")


def init_session_state() -> None:
    if "conversation" not in st.session_state:
        st.session_state.conversation = []
    if "chat_status" not in st.session_state:
        st.session_state.chat_status = "idle"
    if "playwright_test_status" not in st.session_state:
        st.session_state.playwright_test_status = "idle"
    if "playwright_test_summary" not in st.session_state:
        st.session_state.playwright_test_summary = ""
    if "playwright_test_steps" not in st.session_state:
        st.session_state.playwright_test_steps = []
    if "playwright_test_logs" not in st.session_state:
        st.session_state.playwright_test_logs = []
    if "playwright_script_status" not in st.session_state:
        st.session_state.playwright_script_status = "idle"
    if "playwright_script_output" not in st.session_state:
        st.session_state.playwright_script_output = ""
    if "playwright_script_summary" not in st.session_state:
        st.session_state.playwright_script_summary = ""


def render_messages() -> None:
    for message in st.session_state.conversation:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def render_status_badge(status_key: str) -> None:
    config = get_status_config(status_key)
    badge_html = (
        f'<div style="display:inline-flex;align-items:center;gap:0.5rem;'
        f'padding:0.35rem 0.85rem;border-radius:999px;font-weight:600;'
        f'background:{config["background"]};'
        f'color:{config["text_color"]};">'
        f'{config["emoji"]} <span>{config["label"]}</span></div>'
    )
    st.markdown(badge_html, unsafe_allow_html=True)


def send_message(user_input: str) -> bool:
    """Send a message to the backend and handle the response."""
    # Input validation
    message = user_input.strip()
    if not message:
        st.warning("Please enter a message before sending.")
        return False
    
    if len(message) > 10000:
        st.error("Message is too long. Maximum length is 10,000 characters.")
        return False

    payload: Dict[str, str] = {"message": message}

    try:
        response = requests.post(CHAT_ENDPOINT, json=payload, timeout=60)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        st.error("Request timed out. The backend is taking too long to respond. Please try again.")
        st.session_state.chat_status = "failed"
        return False
    except requests.exceptions.ConnectionError:
        st.error("Failed to connect to the backend. Please check if the service is running.")
        st.session_state.chat_status = "failed"
        return False
    except requests.exceptions.HTTPError as exc:
        if exc.response.status_code == 503:
            st.error("Service is temporarily unavailable. Please try again later.")
        elif exc.response.status_code == 400:
            try:
                error_detail = exc.response.json().get("detail", "Invalid request")
                st.error(f"Invalid request: {error_detail}")
            except Exception:
                st.error("Invalid request. Please check your input.")
        else:
            st.error(f"Backend returned an error (status {exc.response.status_code}). Please try again.")
        st.session_state.chat_status = "failed"
        return False
    except requests.exceptions.RequestException as exc:
        st.error("An unexpected error occurred while communicating with the backend.")
        st.session_state.chat_status = "failed"
        return False

    try:
        data = response.json()
        bot_reply = data.get("response", "").strip()
        if not bot_reply:
            st.warning("Backend did not return a response.")
            st.session_state.chat_status = "failed"
            return False
    except (ValueError, KeyError):
        st.error("Invalid response format from backend.")
        st.session_state.chat_status = "failed"
        return False

    st.session_state.conversation.append({"role": "assistant", "content": bot_reply})
    return True


def run_playwright_test_agent() -> None:
    """Run the Playwright test agent workflow."""
    st.session_state.playwright_test_status = "in_progress"
    st.session_state.playwright_test_summary = ""
    st.session_state.playwright_test_steps = []
    st.session_state.playwright_test_logs = []

    try:
        with st.spinner("Running Playwright Test Agent workflow..."):
            response = requests.post(
                PLAYWRIGHT_TEST_AGENT_URL,
                json={"prompt": "Execute smoke test scenario"},
                timeout=120,
            )
            response.raise_for_status()
    except requests.exceptions.Timeout:
        st.session_state.playwright_test_status = "failed"
        st.session_state.playwright_test_summary = (
            "Request timed out. The test agent is taking too long to respond."
        )
        return
    except requests.exceptions.ConnectionError:
        st.session_state.playwright_test_status = "failed"
        st.session_state.playwright_test_summary = (
            "Failed to connect to the backend. Please check if the service is running."
        )
        return
    except requests.exceptions.HTTPError as exc:
        st.session_state.playwright_test_status = "failed"
        try:
            error_detail = exc.response.json().get("detail", "Unknown error")
            st.session_state.playwright_test_summary = f"Backend error: {error_detail}"
        except Exception:
            st.session_state.playwright_test_summary = (
                f"Backend returned an error (status {exc.response.status_code})"
            )
        return
    except requests.exceptions.RequestException:
        st.session_state.playwright_test_status = "failed"
        st.session_state.playwright_test_summary = (
            "An unexpected error occurred while communicating with the backend."
        )
        return

    try:
        data = response.json()
        status = data.get("status", "").lower()
        st.session_state.playwright_test_summary = data.get("summary", "")
        st.session_state.playwright_test_steps = data.get("steps") or []
        st.session_state.playwright_test_logs = data.get("logs") or []

        if status == "success":
            st.session_state.playwright_test_status = "success"
        elif status == "in_progress":
            st.session_state.playwright_test_status = "in_progress"
        else:
            st.session_state.playwright_test_status = "failed"
            if not st.session_state.playwright_test_summary:
                st.session_state.playwright_test_summary = (
                    "Playwright Test Agent returned no summary."
                )
    except (ValueError, KeyError):
        st.session_state.playwright_test_status = "failed"
        st.session_state.playwright_test_summary = (
            "Invalid response format from backend."
        )


def generate_playwright_script() -> None:
    """Generate a Playwright script using the script agent."""
    st.session_state.playwright_script_status = "in_progress"
    st.session_state.playwright_script_output = ""
    st.session_state.playwright_script_summary = ""

    try:
        with st.spinner("Generating Playwright script..."):
            response = requests.post(
                PLAYWRIGHT_SCRIPT_AGENT_URL,
                json={"prompt": "Generate a smoke test for https://example.com"},
                timeout=120,
            )
            response.raise_for_status()
    except requests.exceptions.Timeout:
        st.session_state.playwright_script_status = "failed"
        st.session_state.playwright_script_summary = (
            "Request timed out. The script generator is taking too long to respond."
        )
        return
    except requests.exceptions.ConnectionError:
        st.session_state.playwright_script_status = "failed"
        st.session_state.playwright_script_summary = (
            "Failed to connect to the backend. Please check if the service is running."
        )
        return
    except requests.exceptions.HTTPError as exc:
        st.session_state.playwright_script_status = "failed"
        try:
            error_detail = exc.response.json().get("detail", "Unknown error")
            st.session_state.playwright_script_summary = f"Backend error: {error_detail}"
        except Exception:
            st.session_state.playwright_script_summary = (
                f"Backend returned an error (status {exc.response.status_code})"
            )
        return
    except requests.exceptions.RequestException:
        st.session_state.playwright_script_status = "failed"
        st.session_state.playwright_script_summary = (
            "An unexpected error occurred while communicating with the backend."
        )
        return

    try:
        data = response.json()
        status = data.get("status", "").lower()
        st.session_state.playwright_script_output = data.get("script", "")
        st.session_state.playwright_script_summary = data.get("summary", "")

        if status == "success" and st.session_state.playwright_script_output:
            st.session_state.playwright_script_status = "success"
        elif status == "in_progress":
            st.session_state.playwright_script_status = "in_progress"
        else:
            st.session_state.playwright_script_status = "failed"
            if not st.session_state.playwright_script_summary:
                st.session_state.playwright_script_summary = (
                    "Playwright Script Agent returned no script."
                )
    except (ValueError, KeyError):
        st.session_state.playwright_script_status = "failed"
        st.session_state.playwright_script_summary = (
            "Invalid response format from backend."
        )
def render_vertex_ai_chatbot_section() -> None:
    with st.container(border=True):
        st.subheader("AI Chatbot Agent")
        chat_status_config = get_status_config(st.session_state.chat_status)
        render_status_badge(st.session_state.chat_status)
        st.progress(chat_status_config["progress"] / 100.0)
        render_messages()

        if user_input := st.chat_input("Say something to the bot..."):
            # Input validation is handled in send_message
            st.session_state.conversation.append({"role": "user", "content": user_input})
            st.session_state.chat_status = "in_progress"
            if send_message(user_input):
                st.session_state.chat_status = "success"
            else:
                st.session_state.chat_status = "failed"
            st.rerun()


def render_playwright_test_agent_section() -> None:
    with st.container(border=True):
        st.subheader("Playwright Test Agent")
        test_status_config = get_status_config(st.session_state.playwright_test_status)
        render_status_badge(st.session_state.playwright_test_status)
        st.progress(test_status_config["progress"] / 100.0)
        if st.button(
            "Open Playwright Test Agent",
            use_container_width=True,
            key="playwright_test_agent_cta",
        ):
            run_playwright_test_agent()
        if st.session_state.playwright_test_summary:
            st.markdown(f"**Summary:** {st.session_state.playwright_test_summary}")
        if st.session_state.playwright_test_steps:
            st.markdown("**Steps**")
            for idx, step in enumerate(st.session_state.playwright_test_steps, start=1):
                st.markdown(f"{idx}. {step}")
        if st.session_state.playwright_test_logs:
            with st.expander("Logs", expanded=False):
                for entry in st.session_state.playwright_test_logs:
                    st.text(entry)


def render_playwright_script_generation_section() -> None:
    with st.container(border=True):
        st.subheader("Playwright Script Generation")
        script_status_config = get_status_config(st.session_state.playwright_script_status)
        render_status_badge(st.session_state.playwright_script_status)
        st.progress(script_status_config["progress"] / 100.0)
        if st.button(
            "Open Playwright Script Generator",
            use_container_width=True,
            key="playwright_script_generation_cta",
        ):
            generate_playwright_script()
        if st.session_state.playwright_script_summary:
            st.markdown(f"**Summary:** {st.session_state.playwright_script_summary}")
        if st.session_state.playwright_script_output:
            st.code(st.session_state.playwright_script_output, language="python")


def main() -> None:
    init_session_state()

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        render_vertex_ai_chatbot_section()
    with col2:
        render_playwright_test_agent_section()
    with col3:
        render_playwright_script_generation_section()


if __name__ == "__main__":
    main()

