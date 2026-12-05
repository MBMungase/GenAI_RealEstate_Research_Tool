
# Streamlit application

import streamlit as st

from rag import process_urls, generate_answer

# Streamlit run command - streamlit run main.py

# Sample URL - https://timesofindia.indiatimes.com/etimes/trending/happy-diwali-2026-vibrant-wishes-messages-quotes-images-greetings-card-to-share-on-instagram-facebook-and-whatsapp/articleshow/135595126.cms


# Page configuration
st.set_page_config(
    page_title="Insights Tool",
    page_icon="💡",
    layout="wide"
)

st.title("💡 Insights Tool")

st.write(
    "Enter website URLs, process the documents "
    "and ask questions using AI."
)


# Sidebar URL inputs
st.sidebar.header("Website URLs")

url1 = st.sidebar.text_input("Enter First URL")

url2 = st.sidebar.text_input("Enter Second URL")

url3 = st.sidebar.text_input("Enter Third URL")


# Process URL button
if st.sidebar.button("Process URLs"):

    urls = [
        url for url in (url1, url2, url3)
        if url.strip()
    ]

    if not urls:

        st.sidebar.warning(
            "Please provide at least one URL."
        )

    else:

        status_placeholder = st.empty()

        try:

            with st.spinner("Processing website data..."):

                for status in process_urls(urls):
                    status_placeholder.info(status)

            st.success("Website processing completed!")

        except Exception as e:

            st.error(f"URL Processing Error: {str(e)}")


# User question
st.divider()

st.subheader("Ask Your Question")

query = st.text_input(
    "Enter your question:"
)


# Submit button
if st.button("Submit"):

    if not query.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Generating answer..."):

                answer, sources = generate_answer(query)

            st.subheader("Answer")

            st.write(answer)

            if sources:

                st.subheader("Sources")

                for source in sources.splitlines():
                    st.write(source)

        except Exception as e:

            st.error(f"Unable to generate answer: {str(e)}")
            st.exception(e)
