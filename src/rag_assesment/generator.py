
from langchain_groq import ChatGroq


def answer_question(query, results, api_key, model_name):

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if not results:
        return "I couldn't find relevant information in the uploaded resumes or job descriptions."

    llm = ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=0
    )

    context = "\n\n".join(
        [
            f"Source: {item['metadata'].get('source', 'Unknown')}\n"
            f"Document type: {item['metadata'].get('document_type', 'Unknown')}\n"
            f"Content: {item['text']}"
            for item in results
        ]
    )

    prompt = f"""
You are an intelligent JD-Resume analysis assistant.

Answer the user's question using only the retrieved context.

Instructions:
1. Give clear and accurate answers.
2. Do not invent candidate skills or experience.
3. If information is unavailable, say so.
4. Compare resumes and job descriptions when requested.
5. Use bullet points where appropriate.

Retrieved Context:
{context}

User Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content
