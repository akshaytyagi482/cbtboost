from typing import TypedDict,List
from langgraph.graph import StateGraph

class NState(TypedDict):
    skills: List
    name: str
    age: int
    result: str

def node1(state: NState)-> str:
     state['result'] = 'Hey '+ state['name']+'!'
     return state
def node2(state: NState)-> str:
     state['result'] = state['result'] + f' Your age is {state["age"]}'
     return state
def node3(state: NState)-> str:
     state['result'] = state['result'] + f' and your skills are {", ".join(state["skills"])}'
     return state
graph = StateGraph(NState)
graph.add_node('node1',node1)
graph.add_node('node2',node2)
graph.add_node('node3',node3)
graph.add_edge('node1','node2')
graph.add_edge('node2','node3')
graph.set_entry_point('node1')
graph.set_finish_point('node3')

ans = graph.compile()
anss = ans.invoke({'name':'Bob','age':30,'skills':['Python', 'JavaScript']})
print(anss['result'])