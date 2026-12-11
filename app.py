import os
import json
import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain.tools import tool
from langchain.agents import create_agent

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")
youtube_api_key = os.getenv("YOUTUBE_API_KEY")

# Step 1: Initialize the Model
model = init_chat_model(
    model="google_genai:gemini-2.5-flash",
    google_api_key=google_api_key
)

# Step 2: Create Course Research Tool (Tavily)
course_research_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced",
    tavily_api_key=tavily_api_key
)

# Step 3: Create Custom YouTube Course Search Tool
@tool
def search_courses(skill: str) -> str:
    """Search for free video courses and tutorials on YouTube."""
    url = "https://www.googleapis.com/youtube/v3/search"
    params = {
        "part": "snippet",
        "q": f"{skill} complete course tutorial",
        "type": "video",
        "videoDuration": "long",
        "maxResults": 5,
        "order": "relevance",
        "key": youtube_api_key
    }

    response = requests.get(url, params=params)
    data = response.json()
    items = data.get("items", [])

    results = []
    for item in items:
        snippet = item.get("snippet", {})
        video_id = item.get("id", {}).get("videoId", "")
        results.append({
            "title": snippet.get("title", ""),
            "channel": snippet.get("channelTitle", ""),
            "published_date": snippet.get("publishedAt", ""),
            "description": snippet.get("description", "")[:150],
            "link": f"https://www.youtube.com/watch?v={video_id}"
        })

    return json.dumps(results, indent=2)

# Step 4: Define System Prompt
system_prompt = """You are a CourseFinder assistant that helps students discover the best learning resources.
You have access to these tools:
- course_research_tool: Research learning roadmaps, free resources, certification options, and skill prerequisites
- search_courses: Find free video courses and tutorials on YouTube

Help students by:
1. Using course_research_tool to provide a comprehensive learning roadmap
2. Using search_courses to find relevant YouTube tutorials and courses
3. Present results in clear sections: Learning Roadmap and Video Courses

Do NOT use markdown format. Use plain text with clear headings."""

# Step 5: Create and Run the Agent
agent = create_agent(
    model=model,
    tools=[course_research_tool, search_courses],
    system_prompt=system_prompt
)

user_query = "I want to learn Machine Learning from scratch. Show me the best roadmap and find me beginner-friendly courses"

response = agent.invoke({
    "messages": [{"role": "user", "content": user_query}]
})

final_message = response["messages"][-1].content
if isinstance(final_message, list):
    print(final_message[0]["text"])
else:
    print(final_message)