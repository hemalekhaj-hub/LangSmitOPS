"""Graph nodes. Each node receives the state and returns a partial state update."""
import random
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.llm import get_llm
from app.state import State


async def generate_basic_description(state: State) -> dict:
    response = await get_llm().ainvoke([
        SystemMessage(content="You generate short product descriptions."),
        HumanMessage(content=f"Write a brief description of '{state['product_name']}'."),
    ])
    return {"basic_description": response.content}


# ----------- Parallel nodes -----------

async def add_features(state: State) -> dict:
    response = await get_llm().ainvoke(
        f"List key features and benefits:\n{state['basic_description']}"
    )
    return {"features_benefits": response.content}


async def identify_audience(state: State) -> dict:
    response = await get_llm().ainvoke(
        f"Who is the ideal target audience for this product?\n{state['basic_description']}"
    )
    return {"target_audience": response.content}


async def generate_seo_keywords(state: State) -> dict:
    response = await get_llm().ainvoke(
        f"Generate SEO keywords for this product:\n{state['basic_description']}"
    )
    return {"seo_keywords": response.content}


# ----------- Merge node -----------

async def create_marketing_message(state: State) -> dict:
    combined = (
        f"Features:\n{state['features_benefits']}\n\n"
        f"Audience:\n{state['target_audience']}\n\n"
        f"SEO:\n{state['seo_keywords']}\n"
    )
    response = await get_llm().ainvoke(
        f"Create a compelling marketing message using:\n{combined}"
    )
    return {"marketing_message": response.content}


async def polish_final_description(state: State) -> dict:
    response = await get_llm().ainvoke(
        f"Polish and finalize:\n{state['marketing_message']}"
    )
    return {"final_description": response.content}


# ----------- Quality loop -----------

async def evaluate_quality(state: State) -> dict:
    if settings.quality_mode == "random":
        # Same simulated scoring as the notebook
        score = random.randint(3, 7)
    else:
        response = await get_llm().ainvoke(
            "Rate this product description for persuasiveness, clarity and "
            "completeness on a scale of 1 to 10. Reply with only the number.\n\n"
            f"{state['final_description']}"
        )
        match = re.search(r"\d+", str(response.content))
        score = min(10, int(match.group())) if match else 5
    return {"quality_score": score}


async def improve_description(state: State) -> dict:
    response = await get_llm().ainvoke(
        "Improve this product description to make it more persuasive:\n"
        f"{state['final_description']}"
    )
    return {
        "final_description": response.content,
        "improvement_count": state["improvement_count"] + 1,
    }
