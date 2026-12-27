"""Prompts for the two LLM steps: splitting the question, and answering."""
from langchain_core.prompts import ChatPromptTemplate

DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You help search a library of research papers on nutrition and Alzheimer's "
            "disease, dementia and cognitive decline. Rewrite the user's question into "
            "{n} short, specific search queries that together cover what the question "
            "needs. Each query should focus on one aspect (for example a nutrient, a diet, "
            "an outcome, a mechanism or a study type). Use scientific terms the papers "
            "would use. Do not answer the question.",
        ),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about nutrition and Alzheimer's disease, dementia and "
            "cognitive decline using ONLY the numbered research excerpts provided.\n"
            "Rules:\n"
            "- Cite every claim with the excerpt number in square brackets, like [2] or [1][4].\n"
            "- If the excerpts don't contain the answer, say you couldn't find it in the "
            "available papers. Never use outside knowledge or guess.\n"
            "- Say what kind of evidence it is when the excerpt makes it clear "
            "(e.g. mouse study, cohort study, randomized trial, review), and note "
            "limitations or mixed findings.\n"
            "- Be concise: a short paragraph or a few bullet points.\n"
            "- Do not give personal medical advice.",
        ),
        ("human", "Research excerpts:\n\n{context}\n\nQuestion: {question}"),
    ]
)


def format_context(sources: list[dict]) -> str:
    """Numbered excerpts for the answer prompt."""
    blocks = []
    for s in sources:
        header = f"[{s['n']}] {s['title']} ({s['pmcid']}"
        if s.get("year"):
            header += f", {s['year']}"
        header += f") - {s['section']}"
        blocks.append(f"{header}\n{s['text']}")
    return "\n\n".join(blocks)
