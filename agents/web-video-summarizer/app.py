import validators
import streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from youtube_transcript_api import YouTubeTranscriptApi
from secure_fetch import UnsafeURLError, WebsiteFetchError, fetch_website_text
from pytube import YouTube
from langchain.schema import Document
from summary_export import build_summary_export, make_summary_filename, prepare_summary_downloads

st.set_page_config(page_title="Summarize Text from YT or Website", layout="wide")
st.title("Summarize Text from YouTube or Website")
st.subheader("Enter any URL to generate a summary")
st.info("📌 Note: Only YouTube videos that have captions/transcripts can be summarized.")

with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")

generic_url = st.text_input("Enter YouTube or Website URL", label_visibility="collapsed")

prompt_template = """
Provide a detailed summary of the following content in around 300 words:
Content:
{text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])


def get_youtube_transcript(url: str):
    try:
        yt = YouTube(url)
        transcript = YouTubeTranscriptApi.get_transcript(yt.video_id)
        return " ".join(item["text"] for item in transcript)
    except Exception as exc:
        raise Exception(f"Unable to load YouTube transcript: {exc}") from exc


if st.button("Summarize"):
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide all the information correctly")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL (YouTube or Website)")
    else:
        try:
            with st.spinner("Loading content..."):
                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    text_data = get_youtube_transcript(generic_url)
                    if not text_data:
                        st.error("Unable to summarize this video.")
                        st.stop()
                    docs = [Document(page_content=text_data)]
                else:
                    try:
                        website_text = fetch_website_text(generic_url)
                    except (UnsafeURLError, WebsiteFetchError) as fetch_error:
                        st.error(str(fetch_error))
                        st.stop()
                    docs = [Document(page_content=website_text)]

                llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_api_key)
                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                output_summary = chain.invoke({"input_documents": docs})
                summary_text = output_summary["output_text"]
                if not isinstance(summary_text, str) or not summary_text.strip():
                    st.error("The summarizer returned an empty response.")
                    st.stop()

                st.session_state["latest_summary"] = summary_text
                st.session_state["latest_summary_source"] = generic_url.strip()
                st.success("Summary Generated Successfully!")
        except Exception as exc:
            st.error(f"{exc}")

if st.session_state.get("latest_summary"):
    saved_summary = st.session_state["latest_summary"]
    saved_source_url = st.session_state.get("latest_summary_source", "")
    st.subheader("Summary")
    st.caption(f"Source URL: {saved_source_url}")
    st.write(saved_summary)

    downloads = prepare_summary_downloads(saved_summary, saved_source_url)
    st.download_button(
        "Download as TXT",
        data=downloads["txt"],
        file_name=downloads["txt_filename"],
        mime="text/plain; charset=utf-8",
        on_click="ignore",
    )
    st.download_button(
        "Download as Markdown",
        data=downloads["markdown"],
        file_name=downloads["markdown_filename"],
        mime="text/markdown; charset=utf-8",
        on_click="ignore",
    )
