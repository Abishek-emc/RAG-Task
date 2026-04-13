from langchain.tools import tool

@tool
def calculate(num:int)->int:
    """Use this when you want to calculate square of the nummber"""
    return num*num
