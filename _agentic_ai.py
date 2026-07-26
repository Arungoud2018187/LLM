# 3_agentic_ai.py

import ollama

task=input("Enter Task : ")

planner=ollama.chat(
model="qwen3:8b",
messages=[
{
"role":"user",
"content":f"Create a step-by-step plan for this task:\n{task}"
}]
)

plan=planner["message"]["content"]

print("\nPLAN\n")
print(plan)


executor=ollama.chat(
model="qwen2.5:3b",
messages=[
{
"role":"user",
"content":f"Execute this plan:\n{plan}"
}]
)

print("\nFINAL OUTPUT\n")
print(executor["message"]["content"])