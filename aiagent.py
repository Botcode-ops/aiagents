from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(model="gpt-4-0613", temperature=0.7)
response = llm.invoke("what is the meaning of life?")
print(response.content)