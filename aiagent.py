from dotenv import load_dotenv
from langchain_core.tools import structured
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from tool import search_tool
import wikipedia
wikipedia.set_user_agent("MyResearchBot/1.0 (contact@example.com)")

import os
load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: str
    tools_used: list[str]


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
print(OPENAI_API_KEY)
llm = ChatOpenAI(model="gpt-4-0613", temperature=0.7)
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

format_instructions = parser.get_format_instructions()
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        you are a research assistant that will help to generate a research paper. Answer the user query and use necessary tools.
        """,
    ),
    ("placeholder","{chat_history}"), 
    ("human","{input}"),
    ("placeholder","{agent_scratchpad}"),  
])

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
tool = WikipediaQueryRun(api_wrapper=api_wrapper)
all_tools = [tool, search_tool]

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=all_tools   
)

agent_executor = AgentExecutor(agent=agent, tools=all_tools, verbose=True)
user_query = input("What can I research? ")
raw_response = agent_executor.invoke({"input": user_query})

print("\n--- RAW AGENT RESPONSE ---")
print(raw_response["output"])

try:
    print("\n--- FORMATTING TO JSON ---")
    formatting_prompt = ChatPromptTemplate.from_template(
        "Convert the following research text into the requested JSON format.\n{format_instructions}\n\nResearch Text: {text}"
    )
    formatting_chain = formatting_prompt | llm | parser
    structured_response = formatting_chain.invoke({
        "text": raw_response["output"],
        "format_instructions": format_instructions
    })
    
    print("\n--- FINAL STRUCTURED JSON ---")
    print(structured_response.model_dump_json(indent=4))
except Exception as e:
    print("\nError parsing response:", e)
