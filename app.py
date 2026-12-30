import os
import re
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

# Always load .env from the project directory when possible.
PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ENV_FILE = PROJECT_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE)

# Gemini
try:
    from google import genai
except ImportError:
    genai = None


# --------------------------------------------------
# STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="College Large Language Model",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

DATA_DIR = PROJECT_DIR / "data"
BOOK_FILE = DATA_DIR / "book.txt"


# --------------------------------------------------
# LOAD BOOK
# --------------------------------------------------

def load_book():
    """Load the reference book from data/book.txt."""
    if not BOOK_FILE.exists():
        return ""

    try:
        return BOOK_FILE.read_text(
            encoding="utf-8",
            errors="ignore"
        )
    except Exception as e:
        st.error(f"Could not read the book file: {e}")
        return ""


# --------------------------------------------------
# SPLIT BOOK INTO CHAPTERS
# --------------------------------------------------

def split_chapters(text):
    """Split the book into chapters."""

    if not text.strip():
        return {}

    # Supports:
    # Chapter 1
    # CHAPTER 1
    # Chapter I
    # CHAPTER IV
    parts = re.split(
        r"(?im)^\s*(chapter\s+(?:\d+|[ivxlcdm]+).*?)\s*$",
        text
    )

    chapters = {}

    if len(parts) < 2:
        chapters["Book"] = text
        return chapters

    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""

        if body.strip():
            chapters[title] = body.strip()

    return chapters


# --------------------------------------------------
# LOCAL BOOK SEARCH
# --------------------------------------------------

def local_search(question, text, top_k=5):
    """
    Find paragraphs from the book that share words
    with the user's question.
    """

    words = set(
        re.findall(
            r"[a-zA-Z]{3,}",
            question.lower()
        )
    )

    # Remove a few common English words so retrieval
    # focuses more on meaningful terms.
    stop_words = {
        "what", "when", "where", "which", "who", "whom",
        "this", "that", "these", "those", "about", "from",
        "with", "into", "have", "has", "does", "did",
        "are", "was", "were", "will", "would", "could",
        "should", "explain", "please", "give", "tell",
        "show", "can", "you", "your", "the", "and", "for",
        "how", "why"
    }
    words -= stop_words

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    scored = []

    for paragraph in paragraphs:
        paragraph_words = set(
            re.findall(
                r"[a-zA-Z]{3,}",
                paragraph.lower()
            )
        )

        score = len(words & paragraph_words)

        if score:
            scored.append((score, paragraph))

    scored.sort(
        reverse=True,
        key=lambda x: x[0]
    )

    return [
        paragraph
        for _, paragraph in scored[:top_k]
    ]


# --------------------------------------------------
# GEMINI HELPERS
# --------------------------------------------------

def get_gemini_client():
    """Create and return a Gemini client."""
    if genai is None:
        raise RuntimeError(
            "The google-genai package is not installed. "
            "Run: python -m pip install google-genai"
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. "
            "Add GEMINI_API_KEY=your_key_here to the .env file."
        )

    return genai.Client(api_key=api_key)


def get_model_name():
    """
    Get the Gemini model from .env.

    Keep the model in .env so it can be changed without
    modifying this application.
    """
    return os.getenv(
        "GEMINI_MODEL",
        "gemini-3.8-flash"
    ).strip()


def generate_with_retry(client, model_name, prompt, max_retries=4):
    """
    Send a request to Gemini and retry temporary failures.

    Retries:
      - HTTP 503 / UNAVAILABLE
      - HTTP 429 / RESOURCE_EXHAUSTED

    Waits progressively longer between attempts.
    """
    last_error = None

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )

            if not response:
                raise RuntimeError(
                    "Gemini returned no response."
                )

            response_text = getattr(response, "text", None)

            if not response_text or not response_text.strip():
                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            return response_text.strip()

        except Exception as e:
            last_error = e
            error_text = str(e).upper()

            is_temporary = (
                "503" in error_text
                or "UNAVAILABLE" in error_text
                or "429" in error_text
                or "RESOURCE_EXHAUSTED" in error_text
                or "TOO MANY REQUESTS" in error_text
            )

            if not is_temporary:
                raise

            # No need to sleep after the final attempt.
            if attempt == max_retries - 1:
                break

            # 1, 2, 4 seconds.
            wait_time = 2 ** attempt
            time.sleep(wait_time)

    raise last_error


# --------------------------------------------------
# GEMINI LLM
# --------------------------------------------------

def ask_llm(question, context):
    """Send the question and book context to Gemini."""

    if genai is None:
        return (
            "❌ Gemini package is not installed.\n\n"
            "Run this command in your VS Code terminal:\n\n"
            "python -m pip install google-genai"
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        return (
            "❌ Gemini API key is not configured.\n\n"
            "Create a `.env` file in the project folder and add:\n\n"
            "GEMINI_API_KEY=your_key_here\n\n"
            "Then restart Streamlit."
        )

    if not context:
        return (
            "I could not find enough relevant information "
            "in the reference book to answer this question."
        )

    model_name = get_model_name()

    if not model_name:
        return (
            "❌ Gemini model is not configured.\n\n"
            "Add a GEMINI_MODEL value to your .env file."
        )

    try:
        client = get_gemini_client()

        book_context = "\n\n".join(context)

        prompt = f"""
You are a College Large Language Model educational book companion.

Your job is to help students understand the supplied reference book.

IMPORTANT RULES:
1. Answer using the supplied book context.
2. Do not invent information that is not supported by the context.
3. Explain concepts in simple, student-friendly language.
4. If the context does not contain enough information, clearly say that.
5. Use examples when they help explain the concept.
6. Keep answers relevant to the student's question.

BOOK CONTEXT:
{book_context}

QUESTION:
{question}
"""

        return generate_with_retry(
            client=client,
            model_name=model_name,
            prompt=prompt,
            max_retries=4
        )

    except Exception as e:
        error_message = str(e)
        error_upper = error_message.upper()

        # Friendly handling for temporary service overload.
        if (
            "503" in error_upper
            or "UNAVAILABLE" in error_upper
        ):
            return (
                "⚠️ Gemini is temporarily unavailable because "
                "the selected model is experiencing high demand.\n\n"
                "The app automatically retried the request several "
                "times, but Gemini did not become available.\n\n"
                "Please wait a little and try again. Your API key "
                "and application configuration are being reached "
                "successfully."
            )

        # Friendly handling for rate limits / quota.
        if (
            "429" in error_upper
            or "RESOURCE_EXHAUSTED" in error_upper
            or "TOO MANY REQUESTS" in error_upper
        ):
            return (
                "⚠️ Gemini rate limit or quota reached.\n\n"
                "Please wait before trying again, or check the "
                "quota/limits for your Gemini API key."
            )

        # Friendly handling for an invalid/unavailable model.
        if (
            "404" in error_upper
            or "NOT_FOUND" in error_upper
        ):
            return (
                "❌ The configured Gemini model is unavailable "
                "for this API key/project.\n\n"
                f"Current model: `{model_name}`\n\n"
                "Change GEMINI_MODEL in your .env file to a model "
                "that is available to your Gemini API key."
            )

        # Friendly handling for authentication problems.
        if (
            "401" in error_upper
            or "403" in error_upper
            or "UNAUTHENTICATED" in error_upper
            or "PERMISSION_DENIED" in error_upper
            or "INVALID API KEY" in error_upper
        ):
            return (
                "❌ Gemini authentication failed.\n\n"
                "Check GEMINI_API_KEY in your .env file and make "
                "sure the key has access to the selected model."
            )

        # General fallback without a Streamlit traceback.
        return (
            "❌ Gemini API request failed.\n\n"
            f"Error: {error_message}\n\n"
            f"Model: {model_name}\n\n"
            "Please check your Gemini configuration and try again."
        )


# --------------------------------------------------
# CHAPTER SUMMARY
# --------------------------------------------------

def summarize(text):
    """Generate a chapter summary."""

    # Limit context size to keep requests manageable.
    context = text[:12000]

    return ask_llm(
        """
Give a concise chapter summary.

Include:
- Main topic
- Key concepts
- Important points
- Important definitions if present
- A short takeaway for students
""",
        [context]
    )


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

book = load_book()
chapters = split_chapters(book)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "progress" not in st.session_state:
    st.session_state.progress = {}

if "questions" not in st.session_state:
    st.session_state.questions = 0


# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------

st.title("📚 College Large Language Model")

st.caption(
    "Interactive educational companion for a data science book"
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Navigation")

    page = st.radio(
        "Choose a feature",
        [
            "Home",
            "Chapter Summaries",
            "Interactive Q&A",
            "Practical Applications",
            "Learning Progress"
        ]
    )

    st.divider()

    st.info(
        "Add your reference book as `data/book.txt`. "
        "The app uses the book as its knowledge source."
    )


# --------------------------------------------------
# CHECK BOOK
# --------------------------------------------------

if not book:

    st.warning(
        "No book dataset found.\n\n"
        "Create `data/book.txt` and paste "
        "your reference book text into it."
    )

    st.stop()


# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.subheader("Welcome")

    st.write(
        "This application provides an educational companion "
        "for a data science reference book."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Chapters",
        len(chapters)
    )

    c2.metric(
        "Questions asked",
        st.session_state.questions
    )

    completed = sum(
        st.session_state.progress.values()
    )

    c3.metric(
        "Completed",
        completed
    )

    st.markdown("### Features")

    st.markdown(
        """
        - **Chapter Summaries:** Generate concise summaries of book chapters.
        - **Interactive Q&A:** Ask questions about the reference material.
        - **Practical Applications:** Generate examples, exercises and explanations.
        - **Learning Progress:** Track completed chapters.
        """
    )


# --------------------------------------------------
# CHAPTER SUMMARIES
# --------------------------------------------------

elif page == "Chapter Summaries":

    st.subheader("📖 Chapter Summaries")

    titles = list(chapters.keys())

    selected = st.selectbox(
        "Select a chapter",
        titles
    )

    if st.button(
        "Generate Summary",
        type="primary"
    ):

        with st.spinner("Generating summary..."):

            summary = summarize(
                chapters[selected]
            )

            st.write(summary)

        st.session_state.progress[selected] = True


# --------------------------------------------------
# INTERACTIVE Q&A
# --------------------------------------------------

elif page == "Interactive Q&A":

    st.subheader("💬 Interactive Q&A")

    question = st.text_input(
        "Ask a question about the book"
    )

    if st.button(
        "Ask",
        type="primary"
    ):

        if not question.strip():
            st.warning("Please enter a question.")
            st.stop()

        context = local_search(
            question,
            book,
            top_k=5
        )

        st.session_state.questions += 1

        if not context:

            st.warning(
                "I could not find a relevant passage "
                "in the book."
            )

        else:

            with st.spinner("Thinking..."):

                answer = ask_llm(
                    question,
                    context
                )

            st.markdown("### Answer")

            st.write(answer)

            with st.expander(
                "Reference passages"
            ):

                for paragraph in context:

                    st.write(paragraph)


# --------------------------------------------------
# PRACTICAL APPLICATIONS
# --------------------------------------------------

elif page == "Practical Applications":

    st.subheader("🧪 Practical Applications")

    topic = st.text_input(
        "Enter a data science topic"
    )

    request = st.selectbox(
        "What do you want?",
        [
            "Real-world example",
            "Coding exercise",
            "Step-by-step explanation",
            "Practice questions"
        ]
    )

    if st.button(
        "Generate",
        type="primary"
    ):

        if not topic.strip():
            st.warning("Please enter a topic.")
            st.stop()

        context = local_search(
            topic,
            book,
            top_k=6
        )

        if not context:

            st.warning(
                "I could not find this topic "
                "in the reference book."
            )

        else:

            instruction = (
                f"Create a {request.lower()} "
                f"for the topic '{topic}'. "
                "Keep it educational and grounded "
                "in the supplied book."
            )

            with st.spinner("Generating..."):

                result = ask_llm(
                    instruction,
                    context
                )

            st.write(result)


# --------------------------------------------------
# LEARNING PROGRESS
# --------------------------------------------------

elif page == "Learning Progress":

    st.subheader("📈 Learning Progress")

    total = len(chapters)

    completed = sum(
        st.session_state.progress.values()
    )

    progress = (
        completed / total
        if total
        else 0
    )

    st.progress(progress)

    st.write(
        f"{completed} of {total} chapters completed "
        f"({progress * 100:.0f}%)."
    )

    for title in chapters:

        checked = st.checkbox(
            title,
            value=st.session_state.progress.get(
                title,
                False
            )
        )

        st.session_state.progress[title] = checked

#  venv\Scripts\activate
#  python -m streamlit run app.py