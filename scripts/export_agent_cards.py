"""Exporta las Agent Cards (contratos A2A) a agent_cards/*.json.

Cada persona agrega aquí la importación de la CARD de su agente.
Uso: python -m scripts.export_agent_cards
"""
from agents.transactional_agent import CARD as TRANSACTIONAL_CARD

CARDS = [TRANSACTIONAL_CARD]

# Persona 2:  from agents.rag_agent import CARD as RAG_CARD
# Persona 3:  from agents.orchestrator import CARD as ORCH_CARD, ...web_search_agent, summarizer_agent

if __name__ == "__main__":
    for card in CARDS:
        print("->", card.save())
