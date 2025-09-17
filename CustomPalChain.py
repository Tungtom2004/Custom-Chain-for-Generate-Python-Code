#Import libraries
import os, re, textwrap 
from langchain_openai import AzureChatOpenAI
from langchain.schema.runnable import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers.string import StrOutputParser
from dotenv import load_dotenv
load_dotenv()
from math import* 

llm = AzureChatOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    api_version= os.getenv("AZURE_OPENAI_VERSION"),
    temperature=0.2
)

prompt = PromptTemplate.from_template(
    textwrap.dedent(
        """
You are a programmer assistant solve the problem with Python.
Your task is write only a function has the format:

def solve(problem):
    ...

The function MUST return the final answrer(DO NOT PRINT IT)
You MUST folow the rule below:
1. DO NOT import any external libraries(which includes numpy, pandas, torch, tensorflow, sklearn,sympy,etc..), only use standard python libraries like math,random,collections,heapq,functools,itertools, etc.
2. NO I/O operations, NO file operations, work... 
3. Return code in the block ````python ... ```

Problem: {problem}

"""
))

code_block_re = re.compile(r"```python(.*?)```", re.DOTALL | re.IGNORECASE)

def extract_code(text):
    m = code_block_re.search(text)
    return m.group(1).strip() if m else text 

def build_function(payload):
    code = payload["code"]
    ns = {}
    import math 
    ns["math"] = math 
    exec(code,ns,ns)
    if "solve" not in ns or not callable(ns["solve"]):
        raise ValueError("No function solve(problem) in code")
    return {"code":code, "function":ns["solve"],"problem":payload["problem"]}


def run_python(payload):
    function = payload["function"]
    problem = payload["problem"]
    result = function(problem)
    return {**payload, "result":result}

#--CHAIN
#Branch generate code

code_branch = (
    RunnableLambda(lambda s:{"problem":s})
    |prompt
    |llm 
    |StrOutputParser()
    |RunnableLambda(extract_code)
    |RunnableLambda(lambda code:{"code":code})
)

#Merge code and problem for execute function 
merge_inputs = RunnableParallel(code = code_branch, problem = RunnablePassthrough())

#Build function from code and execute it 

chain = (
    merge_inputs
    |RunnableLambda(lambda d:{"code":d["code"]["code"],"problem":d["problem"]})
    |RunnableLambda(build_function)
    |RunnableLambda(run_python)
)

if __name__ == "__main__":
    problem = input("Enter your problem:")
    result = chain.invoke({"problem":problem})
    print(f"Code:\n{result['code']}\n")
    print(f"Result:\n{result['result']}\n")