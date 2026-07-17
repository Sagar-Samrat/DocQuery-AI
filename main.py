import os

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = MistralAIEmbeddings()

vectorstore = Chroma(
    persist_directory= "chroma_db",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 4,
        "fetch_k":10,
        "lambda_mult" :0.5
    }
)

llm = ChatMistralAI(model = "mistral-small-2506")

#prompt template 
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break 
    
    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    
    final_prompt = prompt.invoke({
        "context" :context,
        "question": query
    })
    
    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")
    







# import streamlit as st
# from dotenv import load_dotenv
# from langchain_mistralai import ChatMistralAI
# from langchain_core.messages import HumanMessage, AIMessage

# # Load API keys
# load_dotenv()

# # Page configuration
# st.set_page_config(page_title="Mistral Chat", page_icon="🤖")

# st.title("🤖 Mistral AI Chat")

# # Initialize model
# model = ChatMistralAI(model="mistral-small-2506")

# # Store conversation
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # Display previous messages
# for message in st.session_state.messages:
#     if isinstance(message, HumanMessage):
#         with st.chat_message("user"):
#             st.markdown(message.content)
#     else:
#         with st.chat_message("assistant"):
#             st.markdown(message.content)

# # Chat input
# prompt = st.chat_input("Type your message...")

# if prompt:
#     # Show user message
#     st.session_state.messages.append(HumanMessage(content=prompt))

#     with st.chat_message("user"):
#         st.markdown(prompt)

#     # Get AI response
#     with st.chat_message("assistant"):
#         response = model.invoke(st.session_state.messages)
#         st.markdown(response.content)

#     # Save AI response
#     st.session_state.messages.append(
#         AIMessage(content=response.content)
#     )