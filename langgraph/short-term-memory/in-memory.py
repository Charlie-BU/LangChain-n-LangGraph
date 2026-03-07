import asyncio
from typing import TypedDict, Annotated
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import HumanMessage

from langgraph.llm import prepareLLM

_graph_instance: CompiledStateGraph | None = None
_graph_lock = asyncio.Lock()


class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    answer: str


async def node(state: GraphState) -> GraphState:
    llm = prepareLLM()
    # state["messages"] is a list of messages
    answer = await llm.ainvoke(state["messages"])
    return {"answer": answer.content, "messages": [answer]}


async def getGraphWithShortMemory() -> CompiledStateGraph:
    global _graph_instance
    if _graph_instance is not None:
        return _graph_instance
    async with _graph_lock:
        if _graph_instance is not None:
            return _graph_instance

        graph = StateGraph(
            state_schema=GraphState,
            input_schema=GraphState,
            output_schema=GraphState,
        )
        graph.add_node("node", node)
        graph.set_entry_point("node")
        graph.add_edge("node", END)

        # 短期记忆
        _graph_instance = graph.compile(checkpointer=InMemorySaver())
        return _graph_instance


if __name__ == "__main__":
    async def test():
        graph = await getGraphWithShortMemory()
        # 线程级记忆
        config: RunnableConfig = {"configurable": {"thread_id": "1"}}
        
        # Note: Using add_messages reducer requires list input
        session1 = await graph.ainvoke({"messages": [HumanMessage(content="hi, my name is bob")]}, config)
        print(session1["answer"], end="\n\n")
        
        session2 = await graph.ainvoke({"messages": [HumanMessage(content="write a short poem about cats")]}, config)
        print(session2["answer"], end="\n\n")
        
        session3 = await graph.ainvoke({"messages": [HumanMessage(content="我的名字是什么")]}, config)
        print(session3["answer"], end="\n\n")

    asyncio.run(test())
