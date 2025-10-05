import streamlit as st
from scraper import scrape_website, clean_body_content, split_dom_content
import langchain_helper as lch

st.title("AI Web Scrapper")

url = st.text_input("Enter a website URL: ")

if st.button("Scrape Site"):
    st.write("Scraping website...")

    # Get the html from the url provided, extract the body content & clean it
    result = scrape_website(url)
    body_content = clean_body_content(result)
    cleaned_content = clean_body_content(body_content)

    # Save the cleaned_content as a session variable so it isn't lost if reloads occur
    st.session_state.dom_content = cleaned_content

    # We add an expander to view the DOM content
    with st.expander("View DOM Content:"):
        st.text_area("DOM Content", cleaned_content, height=300)


# If dom_content has been added to the session_state, then execute the following
if "dom_content" in st.session_state:

    query_description = st.text_area("Describe what you want to parse: ")

    if st.button("Parse Content"):
        if query_description:
            st.write("Parsing Content...")

            # get the DOM in chunks to pass to LLM
            dom_chunks = split_dom_content(st.session_state.dom_content, chunk_length=8000)

            st.write(lch.parse_with_openai(dom_chunks, query_description))







