from functools import lru_cache
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from llm import prepareLLM

SYSTEM_PROMPT = """
你是一个智能助手，你的任务是根据用户的问题，调用相应的工具来回答用户的问题。
"""


@lru_cache
def getAgent():
    # 1. Prepare LLM
    llm: ChatOpenAI = prepareLLM()
    # 2. Prepare Tools
    # mcp_psms_list = get_mcp_psms_list()
    # tools: List[BaseTool] = await init_mcp_tools(mcp_psms_list)
    # 3. Init Agent
    agent_instance = create_agent(model=llm, tools=[], system_prompt=SYSTEM_PROMPT)

    return agent_instance


if __name__ == "__main__":
    agent = getAgent()
    """
    create_agent 本身是无状态的，只有本次调用传入的 messages 会被模型看到；
    每次 invoke 都是一个全新的输入，而且还是字符串而不是消息列表，历史对话没有被保留下来，所以无法记住名字。
    """
    print(agent.invoke({"messages": "你好，我叫Charlie"}))
    print(agent.invoke({"messages": "你好，我的名字是什么"}))
