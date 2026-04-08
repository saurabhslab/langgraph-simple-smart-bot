from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph
from typing import TypedDict
from dotenv import load_dotenv
load_dotenv(override=True)

class State(TypedDict):
    message: str
    category: str
    response: str

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash-lite",
    temperature = 0.7    
)

def classify_node(state: State):
    msg = state["message"].lower()
    if any(word in msg for word in ["add", "sum", "multiply", "divide", "+", "-", "*", "/"]):
        category = "math"
    else:
        category = "general"
    return {"category": category}


def math_node(state: State):
    try:
        result = eval(state["message"])  
        return {"response": f"Math result: {result}"}
    except:
        return {"response": "Invalid math expression"}
    
def ai_node(state: State):
    reply = llm.invoke(state["message"])
    return {"response": reply.content}

graph = StateGraph(State)

graph.add_node("classifier", classify_node)
graph.add_node("math", math_node)
graph.add_node("ai", ai_node)

graph.set_entry_point("classifier")

def route(state: State):
    if state["category"] == "math":
        return "math"
    else:
        return "ai"

graph.add_conditional_edges(
    "classifier",
    route
)

graph.set_finish_point("math")
graph.set_finish_point("ai")

app = graph.compile()


result1 = app.invoke({"message": "2 + 3 * 5"})
print(result1["response"])

result2 = app.invoke({"message": "What is AI?"})
print(result2["response"])