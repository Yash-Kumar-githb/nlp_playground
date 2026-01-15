import streamlit as st
import nltk


st.title("NLP Playground")
text = st.text_area("Enter text for NLP processing:")

if st.button("Word Tokenize"):
    st.write(nltk.word_tokenize(text))  

if st.button("Sentence Tokenize"):
    st.write(nltk.sent_tokenize(text))

if st.button("Stemming"):
    stemmer = nltk.PorterStemmer()
    tokens = nltk.word_tokenize(text)
    stemmed = [stemmer.stem(token) for token in tokens]
    st.write(stemmed)

if st.button("Lemmatization"):
    lemmatizer = nltk.WordNetLemmatizer()
    tokens = nltk.word_tokenize(text)
    lemmatized = [lemmatizer.lemmatize(token) for token in tokens]
    st.write(lemmatized)


if st.button("POS Tagging"):
    tokens = nltk.word_tokenize(text)
    pos_tags = nltk.pos_tag(tokens)
    st.write(pos_tags)

if st.button("WordCloud"):
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt
    import numpy as np

    wordcloud = WordCloud( width=800, height=400,background_color="white").generate(text)

# Create a figure
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(np.array(wordcloud.to_image()), interpolation='bilinear')
    ax.axis('off')

    # Display in Streamlit
    st.pyplot(fig)


