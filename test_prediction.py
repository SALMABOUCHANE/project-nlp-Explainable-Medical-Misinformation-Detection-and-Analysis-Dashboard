st.subheader("Why this prediction?")

for item in result["top_words"]:
    word = item["word"]
    contribution = item["contribution"]

    st.write(
        f"**{word}** — Contribution: {contribution:.4f}"
    )