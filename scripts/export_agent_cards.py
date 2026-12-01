"""Exporta las Agent Cards (contratos A2A) a agent_cards/*.json.

Cada persona agrega aquí la importación de la CARD de su agente.
Uso: python -m scripts.export_agent_cards
"""
from agents.orchestrator import CARD as ORCHESTRATOR_CARD
from agents.rag_agent import CARD as RAG_CARD
from agents.summarizer_agent import CARD as SUMMARIZER_CARD
from agents.transactional_agent import CARD as TRANSACTIONAL_CARD
from agents.web_search_agent import CARD as WEB_SEARCH_CARD

CARDS = [ORCHESTRATOR_CARD, RAG_CARD, WEB_SEARCH_CARD, SUMMARIZER_CARD, TRANSACTIONAL_CARD]

if __name__ == "__main__":
    for card in CARDS:
        print("->", card.save())
