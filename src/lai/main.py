import os
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain.chat_models import init_chat_model


def main():
    llm = OllamaLLM(name="gemma3:1b")
    system_prompt = "Tu es un assistant expert. Tu vas répondre aux questions de l'utilisateur. Si tu n'as pas la réponse, tu n'inventes rien, et tu dis que tu ne sais pas."

    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=system_prompt), HumanMessage(content="Présente toi.")]
    )

    response = llm.invoke(prompt)
    print(response["answer"])


if __name__ == "__main__":
    main()
