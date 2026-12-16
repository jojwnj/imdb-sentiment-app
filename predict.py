# ============================================================
# app.py - web app for imdb movie review sentiment prediction
# topic 1 - deep learning course design
# 深度学习课程设计
# ============================================================
# source and reference:
# - model: model.keras from train.py (keras imdb dataset)
# - dataset: https://ai.stanford.edu/~amaas/data/sentiment/
# - keras docs: https://keras.io/api/datasets/imdb/
# - streamlit docs: https://docs.streamlit.io/
# - lexicon: lexicon.py (english + chinese + gen z slang)
# ============================================================

import re
import streamlit as st
import tensorflow as tf
from lexicon import ALL_POSITIVE_EN, ALL_NEGATIVE_EN, CN_ALL

@st.cache_resource
def load_all():
    model = tf.keras.models.load_model('model.keras')
    word_index = tf.keras.datasets.imdb.get_word_index()
    return model, word_index

model, word_index = load_all()
MAXLEN = 200

# backup core words so short input like bad / good always works
CORE_NEG = {
    "bad", "worst", "worse", "terrible", "awful", "horrible", "boring",
    "bored", "trash", "garbage", "rubbish", "crap", "shit", "useless",
    "waste", "disaster", "flop", "fail", "failed", "stupid", "dumb",
    "ugly", "hate", "dislike", "scam", "sucks", "suck", "lame", "poor"
}
CORE_POS = {
    "good", "great", "best", "better", "excellent", "amazing", "awesome",
    "love", "loved", "like", "liked", "enjoy", "enjoyed", "fun", "funny",
    "nice", "beautiful", "perfect", "masterpiece", "wonderful", "cool"
}

NEGATION_PHRASES = {
    "dont like": "neg", "don't like": "neg", "do not like": "neg",
    "didnt like": "neg", "didn't like": "neg", "eww": "neg", "ew": "neg",
    "soso": "neg", "so so": "neg", "meh": "neg", "mid": "neg",
    "cringe": "neg", "trash": "neg", "garbage": "neg", "big l": "neg",
    "ratio": "neg", "flop": "neg", "waste of time": "neg",
    "not good": "neg", "not great": "neg", "not worth": "neg",
    "not recommend": "neg", "boring af": "neg",
    "not bad": "pos", "goat": "pos", "slay": "pos", "fire": "pos",
    "lit": "pos", "peak": "pos", "banger": "pos", "based": "pos",
    "big w": "pos", "yyds": "pos"
}

POSITIVE_SLANG_DISGUISED = {
    "insane": "great", "crazy": "great", "wild": "great", "chaotic": "great",
    "messy": "great", "unhinged": "great", "over-the-top": "great",
    "loud": "great", "unruly": "great", "reckless": "great",
    "janky": "charming", "rough": "charming", "flawed": "charming",
    "imperfect": "charming", "gritty": "charming", "unpolished": "charming",
    "sick": "great", "ill": "great", "dope": "great", "savage": "great",
    "killer": "great", "deadly": "great", "massive": "great",
    "monster": "great", "beast": "great", "slay": "great",
    "slaps": "great", "goes hard": "great", "hits different": "great",
    "hits hard": "great", "hard": "great", "fire": "great",
    "banger": "great", "peak": "great", "based": "great",
    "cracked": "great", "goated": "great", "goat": "great",
    "vibe": "great", "vibes": "great", "immaculate": "great"
}

POSITIVE_PHRASES_DISGUISED = [
    "in the best way", "in the best possible way", "crazy good",
    "insane in the best way", "wild but fun", "messy but fun",
    "unhinged but fun", "chaotic but fun", "over the top but fun",
    "hits different", "adds more charm", "more memorable",
    "not safe or boring", "never felt tired", "never got bored",
    "never bored", "so bad it's good", "so bad its good"
]

def is_chinese(text):
    return bool(re.search(r'[\u4e00-\u9fff]', text))

def chinese_counts(text):
    pos = 0
    neg = 0
    for cn, en in CN_ALL.items():
        if cn in text:
            if en == "good":
                pos += 1
            elif en == "bad":
                neg += 1
    return pos, neg

def chinese_to_en(text):
    pos, neg = chinese_counts(text)
    words = []
    if pos:
        words.append("good")
    if neg:
        words.append("terrible boring")
    return " ".join(words)

def encode(text):
    seq = []
    for w in text.lower().split():
        idx = word_index.get(w)
        if idx is not None and idx + 3 < 10000:
            seq.append(idx + 3)
        else:
            seq.append(2)
    return seq

def normalize_typo(text):
    lower = text.lower().strip()
    words = []
    for w in lower.split():
        out = []
        for i, ch in enumerate(w):
            if i == 0 or ch != w[i - 1]:
                out.append(ch)
        words.append("".join(out))
    return " ".join(words)

def predict(text):
    text = normalize_typo(text)
    chinese = is_chinese(text)

    if chinese:
        pos_hits, neg_hits = chinese_counts(text)
        en_text = chinese_to_en(text)
        text_for_model = en_text if en_text.strip() else "good"
        disguised_pos = 0
        core_neg_hits = 0
        core_pos_hits = 0
    else:
        lowered = text.lower()
        words_lower = lowered.split()

        pos_hits = sum(1 for w in words_lower if w in ALL_POSITIVE_EN)
        neg_hits = sum(1 for w in words_lower if w in ALL_NEGATIVE_EN)

        core_neg_hits = sum(1 for w in words_lower if w in CORE_NEG)
        core_pos_hits = sum(1 for w in words_lower if w in CORE_POS)
        neg_hits += core_neg_hits * 2
        pos_hits += core_pos_hits * 2

        if lowered in ALL_POSITIVE_EN or lowered in CORE_POS:
            pos_hits += 3
        if lowered in ALL_NEGATIVE_EN or lowered in CORE_NEG:
            neg_hits += 3

        for phrase in ALL_POSITIVE_EN:
            if " " in phrase and phrase in lowered:
                pos_hits += 1
        for phrase in ALL_NEGATIVE_EN:
            if " " in phrase and phrase in lowered:
                neg_hits += 1

        disguised_pos = 0
        for word in POSITIVE_SLANG_DISGUISED:
            if word in lowered:
                count = lowered.count(word)
                disguised_pos += count
                neg_hits -= count
        for phrase in POSITIVE_PHRASES_DISGUISED:
            if phrase in lowered:
                disguised_pos += 2
        pos_hits += disguised_pos

        text_for_model = text
        for phrase, kind in NEGATION_PHRASES.items():
            if phrase in lowered:
                if kind == "neg" and disguised_pos == 0:
                    neg_hits += 3
                    text_for_model = "terrible boring bad"
                elif kind == "pos":
                    pos_hits += 3
                    text_for_model = "great good love"
                break

    padded = tf.keras.preprocessing.sequence.pad_sequences([encode(text_for_model)], maxlen=MAXLEN)
    prob = float(model.predict(padded, verbose=0)[0][0])

    diff = pos_hits - neg_hits
    if diff > 0:
        prob = min(1.0, prob + 0.08 * diff)
    elif diff < 0:
        prob = max(0.0, prob + 0.08 * diff)

    if len(text.split()) <= 3 and disguised_pos == 0:
        if core_neg_hits > 0 and core_neg_hits >= core_pos_hits:
            prob = min(prob, 0.10)
        elif core_pos_hits > core_neg_hits:
            prob = max(prob, 0.90)
        elif neg_hits > pos_hits:
            prob = min(prob, 0.15)
        elif pos_hits > neg_hits:
            prob = max(prob, 0.85)

    if len(text.split()) > 20 and disguised_pos >= 3:
        prob = max(prob, 0.55)

    conf = prob if prob >= 0.5 else 1 - prob

    if chinese:
        label = "好评 (Positive)" if prob >= 0.5 else "差评 (Negative)"
    else:
        label = "Positive (Good Review)" if prob >= 0.5 else "Negative (Bad Review)"
    return label, conf

# ---------------- streamlit ui ----------------
st.title("IMDB Movie Review Sentiment (English / 中文)")
st.caption("深度学习课程设计 - Deep Learning Course Design | Model: Keras Sequential | Test Accuracy: 85.79%")
st.write("Type an English, Chinese, or internet slang movie review below, then click predict")

text = st.text_area("Movie Review / 电影评论:", height=120)

if st.button("Predict"):
    if text.strip() == "":
        st.warning("please type a review first")
    else:
        st.markdown(f"**Review:** {text}")
        st.markdown(f"**Language detected:** {'Chinese 中文' if is_chinese(text) else 'English'}")

        with st.spinner("predicting..."):
            label, conf = predict(text)

        if "Positive" in label or "好评" in label:
            st.success(label)
        else:
            st.error(label)
        st.write(f"Confidence: {conf:.2%}")