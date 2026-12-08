from langchain_core.output_parsers import StrOutputParser
parser = StrOutputParser()

from langchain_core.runnables import RunnableConfig
config: RunnableConfig = {"configurable":{"thread_id":"1"}}

from langchain.chat_models import init_chat_model
model = init_chat_model("google_genai:gemini-3.5-flash-lite")

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "who is president of india?"),
    ("ai", "The president of India is Droupadi Murmu."),
    ("user","{question}")
])

chain = prompt | model | parser

response = chain.invoke({"question":"who is their prime minister"})
print(response)