import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langgraph.runtime import Runtime
from langchain_core.runnables import RunnableConfig
from typing import Any
import pprint
from functools import lru_cache

from llm import prepareLLM

pp = pprint.PrettyPrinter(indent=4)

SYSTEM_PROMPT = """
你是一个智能助手，需要用15个字以内回答用户的问题。
"""


# todo: trim策略有问题
@before_model  # 在 agent 调用 LLM 生成回复之前执行
def trimMessages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Keep only the last few messages to fit context window."""
    messages = state["messages"]
    # print("trim前：\n", messages, "\n")

    if len(messages) <= 3:
        return None  # No changes needed

    first_msg = messages[0]
    recent_messages = messages[-3:] if len(messages) % 2 == 0 else messages[-4:]
    # 始终保留首条信息
    new_messages = [first_msg] + recent_messages

    # 先删除所有消息，再添加最近的消息
    after_trim = {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *new_messages]}
    pp.pprint(after_trim["messages"])
    print("\n")

    return after_trim


@lru_cache
def getAgentWithShortMemory():
    llm = prepareLLM()
    agent_instance = create_agent(
        model=llm,
        tools=[],
        middleware=[trimMessages],
        checkpointer=InMemorySaver(),  # 内存级记忆，进程重启即丢失
        system_prompt=SYSTEM_PROMPT,
    )

    return agent_instance


if __name__ == "__main__":
    agent = getAgentWithShortMemory()
    # 线程级记忆
    config: RunnableConfig = {"configurable": {"thread_id": "1"}}
    session1 = agent.invoke({"messages": "今天天气真好"}, config)
    print(session1["messages"][-1].content, end="\n\n")

    session2 = agent.invoke({"messages": "你好，我叫Charlie"}, config)
    print(session2["messages"][-1].content, end="\n\n")

    session3 = agent.invoke({"messages": "你喜欢做什么"}, config)
    print(session3["messages"][-1].content, end="\n\n")

    session4 = agent.invoke({"messages": "我是一个RD工程师"}, config)
    print(session4["messages"][-1].content, end="\n\n")

    session5 = agent.invoke({"messages": "我的名字是什么"}, config)
    print(session5["messages"][-1].content, end="\n\n")
