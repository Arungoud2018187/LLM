# 2_prompt_chaining.py

import ollama

topic=input("Enter Topic : ")

summary=ollama.chat(
model="qwen2.5:3b",
messages=[
{
"role":"user",
"content":f"Summarize this topic:\n{topic}"
}]
)

summary_text=summary["message"]["content"]

print("\nSUMMARY\n")
print(summary_text)


points=ollama.chat(
model="qwen2.5:3b",
messages=[
{
"role":"user",
"content":f"Extract key points from:\n{summary_text}"
}]
)

points_text=points["message"]["content"]

print("\nKEY POINTS\n")
print(points_text)


questions=ollama.chat(
model="qwen3:8b",
messages=[
{
"role":"user",
"content":f"Generate 3 questions from:\n{points_text}"
}]
)

print("\nQUESTIONS\n")
print(questions["message"]["content"])