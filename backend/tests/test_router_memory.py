from services.conversation_memory import ConversationMemory
from services.query_router import QueryRouter


def test_router_selects_structured_and_hybrid_paths():
    router = QueryRouter()

    assert router.route("How many rows exist?") == "analytics"
    assert router.route("What is the dataset?") == "knowledge_base"
    assert router.route("Explain the average patient outcome") == "hybrid"
    assert router.route("Explain diabetes trends") == "knowledge_base"
    assert router.route("Why are high-readmission patients risky?") == "hybrid"


def test_memory_contextualizes_follow_up():
    memory = ConversationMemory(history_length=4)
    memory.add("session", "Tell me about diabetic patients", "They are described in the dataset.")

    contextualized = memory.contextualize("session", "What about those above age 60?")

    assert "Tell me about diabetic patients" in contextualized
    assert "above age 60" in contextualized
