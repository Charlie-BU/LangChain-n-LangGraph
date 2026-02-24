import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain_core.runnables import RunnableConfig
from functools import lru_cache

from llm import prepareLLM


@lru_cache
def getAgentWithShortMemory():
    llm = prepareLLM()
    agent_instance = create_agent(
        model=llm,
        tools=[],
        checkpointer=InMemorySaver(),  # 内存级记忆，进程重启即丢失
    )

    return agent_instance


if __name__ == "__main__":
    agent = getAgentWithShortMemory()
    # 线程级记忆
    config: RunnableConfig = {"configurable": {"thread_id": "1"}}
    session1 = agent.invoke({"messages": "hi, my name is bob"}, config)
    session2 = agent.invoke({"messages": "write a short poem about cats"}, config)
    session3 = agent.invoke({"messages": "我的名字是什么"}, config)

    print(session1["messages"][-1].content, end="\n\n")
    print(session2["messages"][-1].content, end="\n\n")
    print(session3["messages"][-1].content, end="\n\n")
