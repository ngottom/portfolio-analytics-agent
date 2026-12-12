import json
import logging
import re
import sys

from dotenv import load_dotenv
from google import genai

from sql_tool import run_sql_query
from exposure_tool import calculate_sector_exposure, format_exposure

load_dotenv()

logger = logging.getLogger(__name__)

CLASSIFY_PROMPT = """\
You are a routing agent for a portfolio analytics system. Given a user question, \
decide which tool to use.

Tools:
1. "text2sql" — for any question that can be answered by querying the database \
(counts, lists, aggregations, filtering, joins, etc.)
2. "exposure_calculator" — ONLY for questions that specifically ask about \
sector exposure or sector exposure breakdown for a particular portfolio.

Respond with a JSON object (no markdown fences, no explanation):
- If text2sql: {"tool": "text2sql"}
- If exposure_calculator: {"tool": "exposure_calculator", "portfolio_name": "<exact portfolio name>"}

For the portfolio_name, infer the full portfolio name from context. Common names include \
funds like "Tech Innovation Fund", "Growth Equity Fund", "International Equity Fund", etc.
"""


class PortfolioAgent:
    def __init__(self):
        self.client = genai.Client()
        self._classify_cache: dict[str, dict] = {}

    def clear_cache(self) -> None:
        """Clear the classification cache."""
        self._classify_cache.clear()
        logger.info("Classification cache cleared")

    def cache_info(self) -> dict:
        """Return cache statistics."""
        return {"classification_cache_size": len(self._classify_cache)}

    def _classify(self, question: str) -> dict:
        """Use Gemini to classify the question and extract parameters."""
        if question in self._classify_cache:
            logger.info("Classification cache hit for: %s", question)
            return self._classify_cache[question]

        logger.info("Classifying question: %s", question)
        try:
            response = self.client.models.generate_content(
                model="gemini-3.1-flash-lite-preview",
                contents=question,
                config=genai.types.GenerateContentConfig(
                    system_instruction=CLASSIFY_PROMPT,
                    temperature=0.0,
                ),
            )
        except Exception as e:
            logger.error("Gemini API error during classification: %s", e)
            raise RuntimeError(f"Failed to classify question (API error): {e}") from e

        raw = response.text.strip()
        logger.debug("Raw classification response: %s", raw)
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            classification = json.loads(raw)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse classification response: %s", raw)
            raise ValueError(
                f"Could not parse classification response from LLM: {raw[:200]}"
            ) from e

        if "tool" not in classification:
            logger.error("Classification missing 'tool' key: %s", classification)
            raise ValueError(f"Classification response missing 'tool' key: {classification}")

        logger.info("Classification result: %s", classification)
        self._classify_cache[question] = classification
        return classification

    def ask(self, question: str) -> str:
        """Route a question to the appropriate tool and return the answer."""
        if not question or not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        question = question.strip()
        logger.info("Received question: %s", question)
        classification = self._classify(question)
        tool = classification.get("tool")

        if tool == "exposure_calculator":
            portfolio_name = classification.get("portfolio_name", "")
            if not portfolio_name:
                raise ValueError(
                    "Exposure calculator requires a portfolio name, but none was extracted from the question."
                )
            logger.info("Routing to exposure calculator for portfolio: %s", portfolio_name)
            result = calculate_sector_exposure(portfolio_name)
            logger.info("Exposure result: %d sectors, total_equity_weight=%.4f",
                        len(result["exposures"]), result["total_equity_weight"])
            return format_exposure(result)
        else:
            if tool != "text2sql":
                logger.warning("Unexpected tool value '%s', falling back to SQL", tool)
            logger.info("Routing to SQL query tool")
            result = run_sql_query(question)
            logger.info("SQL query returned %d rows", len(result["results"]))
            return result["formatted"]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    agent = PortfolioAgent()
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "How many portfolios do we have in total?"
    print(f"Question: {question}\n")
    answer = agent.ask(question)
    print(answer)
