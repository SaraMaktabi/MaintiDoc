"""Tests de la phase 2 : prompts versionnés, schémas, RRF, reranking, VLM et
règles de réponse structurée (citations, incertitude, abstention).

Aucun modèle n'est chargé : LLM, VLM, recherche et reranker sont simulés.

    uv run python -m unittest tests.test_phase2 -v
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Journal d'audit des tests : jamais dans logs/ du projet.
os.environ.setdefault("MAINTIDOC_AUDIT_LOG", os.path.join(tempfile.gettempdir(), "maintidoc-tests-audit.jsonl"))
os.environ.setdefault("MAINTIDOC_APPROVAL_SECRET", "test-only-secret-" + "x" * 32)

from maintidoc.answering import answer_question, check_citations, is_out_of_scope
from maintidoc.prompts import load_prompt, render
from maintidoc.retrieval import Candidate, RetrievalOutput, rerank, rrf_fuse
from maintidoc.schemas import (
    Answer,
    EvidenceCheck,
    LLMAnswer,
    VisualObservation,
)
from maintidoc.vlm import VLMError, analyze_image

GROUPS = ["maintenance"]


def _meta(element_id: str, page: int, **extra) -> dict:
    return {
        "document_id": "manuel_pompe_adh", "page": page, "element_id": element_id,
        "document_title": "Pompes centrifuges horizontales ADH — manuel",
        "access_groups": "maintenance", **extra,
    }


def _candidates() -> list[Candidate]:
    return [
        Candidate(id="a", metadata=_meta("table_9_0", 9), text="| ADH 140 | 3.0 kW |",
                  content_type="table", retrievers=["semantic", "lexical"], rerank_score=0.9),
        Candidate(id="b", metadata=_meta("text_4_0", 4), text="Ne pas utiliser en atmosphère explosive.",
                  content_type="text", retrievers=["semantic"], rerank_score=0.6),
    ]


def fake_retriever(evidence=None):
    def retriever(question, *, groups, photo_path=None, mode="base"):
        retriever.calls += 1
        items = _candidates() if evidence is None else evidence
        return RetrievalOutput(evidence=items, candidates=items, reranker="base:test")
    retriever.calls = 0
    return retriever


class FakeLLM:
    """Renvoie des réponses prédéfinies selon le schéma demandé."""

    def __init__(self, answer: LLMAnswer | None = None, check: EvidenceCheck | None = None):
        self.answer = answer or LLMAnswer(
            status="answered",
            answer="La pompe ADH 140 a une puissance de 3,0 kW [E1].",
            cited_evidence=["E1"],
        )
        self.check = check or EvidenceCheck()
        self.calls: list[str] = []
        self.users: dict[str, str] = {}

    def __call__(self, system, user, schema):
        self.calls.append(schema.__name__)
        self.users[schema.__name__] = user
        return self.answer if schema is LLMAnswer else self.check


def run(question="Puissance de la pompe ADH 140 ?", **kwargs):
    kwargs.setdefault("groups", GROUPS)
    kwargs.setdefault("retriever", fake_retriever())
    kwargs.setdefault("llm", FakeLLM())
    kwargs.setdefault("evidence_llm_check", True)
    return answer_question(question, **kwargs)


class PromptTests(unittest.TestCase):
    def test_all_prompt_files_load_with_matching_ids(self):
        for path in (ROOT / "prompts").glob("*_v*.yaml"):
            prompt_id, version = path.stem.rsplit("_v", 1)
            prompt = load_prompt(prompt_id, int(version))
            self.assertEqual(prompt.ref, path.stem)
            self.assertTrue(prompt.system or prompt.extra)

    def test_required_prompts_exist(self):
        expected = {
            "answer": "answer_v3",              # v3 : titre, sécurité d'abord, historique
            "visual_analysis": "visual_analysis_v1",
            "evidence_check": "evidence_check_v2",
            "ticket_draft": "ticket_draft_v2",
            "orchestrator_plan": "orchestrator_plan_v1",
        }
        for prompt_id, ref in expected.items():
            self.assertEqual(load_prompt(prompt_id).ref, ref)

    def test_render_replaces_only_given_keys(self):
        self.assertEqual(render("{a} et {b} et {x:1}", a="A"), "A et {b} et {x:1}")


class SchemaTests(unittest.TestCase):
    def test_specification_example_is_valid(self):
        example = """{
          "status": "needs_clarification",
          "answer": "Le modèle de l'équipement doit être confirmé.",
          "citations": [{"document_id": "manuel_pompe_a", "page": 18, "element_id": "figure_18_2"}],
          "uncertainties": ["La plaque signalétique est illisible."],
          "clarification_question": "Pouvez-vous photographier la plaque signalétique ?",
          "proposed_action": null
        }"""
        answer = Answer.model_validate_json(example)
        self.assertEqual(answer.citations[0].element_id, "figure_18_2")

    def test_unknown_status_is_rejected(self):
        with self.assertRaises(Exception):
            LLMAnswer.model_validate({"status": "peut-être", "answer": "x"})


class FusionAndRerankTests(unittest.TestCase):
    def test_rrf_accumulates_scores_and_retrievers(self):
        rows = {
            "semantic": [{"id": "x", "metadata": _meta("text_1_0", 1), "text": "x"},
                         {"id": "y", "metadata": _meta("text_2_0", 2), "text": "y"}],
            "lexical": [{"id": "y", "metadata": _meta("text_2_0", 2), "text": "y"}],
        }
        fused = rrf_fuse(rows)
        self.assertEqual(fused[0].id, "y")
        self.assertEqual(fused[0].retrievers, ["semantic", "lexical"])
        self.assertAlmostEqual(fused[0].rrf_score, 1 / 62 + 1 / 61)

    def test_figure_found_by_clip_and_by_description_is_merged(self):
        rows = {
            "clip_text": [{"id": "doc:figure_6_0", "content_type": "image",
                           "metadata": _meta("figure_6_0", 6, description="schéma"),
                           "text": "schéma"}],
            "semantic": [{"id": "doc:figure_6_0", "content_type": "image_description",
                          "metadata": _meta("figure_6_0", 6, image_path="data/images/x.png"),
                          "text": "Description visuelle : schéma"}],
        }
        fused = rrf_fuse(rows)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].content_type, "image_description")
        self.assertEqual(fused[0].image_path, "data/images/x.png")

    def test_rerank_orders_filters_and_keeps_strong_photo_match(self):
        candidates = [
            Candidate(id=str(i), metadata=_meta(f"text_{i}_0", i), text=t, content_type="text")
            for i, t in enumerate(["peu utile", "très utile", "moyen"])
        ]
        candidates.append(Candidate(id="photo", metadata=_meta("figure_6_0", 6), text="figure",
                                    content_type="image", photo_distance=0.01))
        scores = {"peu utile": 0.01, "très utile": 0.95, "moyen": 0.5, "figure": 0.002}
        kept = rerank("q", candidates, mode="base", top_k=5, min_score=0.1,
                      scorer=lambda pairs: [scores[t] for _, t in pairs])
        self.assertEqual([c.id for c in kept], ["1", "2", "photo"])
        self.assertGreater(kept[0].rerank_score, 0.9)

    def test_rerank_none_keeps_rrf_order(self):
        candidates = _candidates()
        self.assertEqual(rerank("q", candidates, mode="none", top_k=1), candidates[:1])


class AnswerPipelineTests(unittest.TestCase):
    def _safety_candidates(self):
        return [
            Candidate(id="t", metadata=_meta("table_25_0", 25), text="| 4.4 Roulements usés | Ouvrir la pompe |",
                      content_type="table", retrievers=["semantic"], rerank_score=0.9),
            Candidate(id="s", metadata=_meta("text_20_0", 20),
                      text="ATTENTION: vérifier qu'il n'y a pas de bruit anormal. Si c'est le cas, "
                           "arrêtez immédiatement la pompe. ATTENTION : ne pas installer de filtres.",
                      content_type="text", retrievers=["lexical"], rerank_score=0.5),
        ]

    def test_safety_notice_opens_the_answer_with_its_citation(self):
        llm = FakeLLM(answer=LLMAnswer(status="answered", answer="Roulements usés : ouvrir la pompe [E1].",
                                       cited_evidence=["E1"]))
        result = run("La pompe fait un bruit anormal, que faire ?", llm=llm,
                     retriever=fake_retriever(self._safety_candidates()))
        self.assertTrue(result.answer.answer.startswith(
            "**Sécurité d'abord** : Vérifier qu'il n'y a pas de bruit anormal. Si c'est le cas, "
            "arrêtez immédiatement la pompe. [manuel_pompe_adh p.20 text_20_0]"
        ))
        self.assertIn(("manuel_pompe_adh", 20, "text_20_0"),
                      [(c.document_id, c.page, c.element_id) for c in result.answer.citations])

    def test_model_text_is_cleaned_of_rule_violations(self):
        llm = FakeLLM(answer=LLMAnswer(
            status="answered", proposed_action="Préparer un ticket de maintenance.",
            answer=("Observation visuelle : la pompe vibre. Puissance 3,0 kW [E1].\n"
                    "Historique : joint remplacé récemment [E2].\n"
                    "Action conseillée : préparer un ticket."),
            cited_evidence=["E1"],
        ))
        answer = run(llm=llm).answer.answer
        self.assertNotIn("Observation visuelle", answer)       # aucune photo fournie
        self.assertIn("Historique: joint remplacé récemment.", answer)
        self.assertTrue(answer.startswith("La pompe vibre."))
        self.assertNotIn("Action conseillée", answer)
        self.assertIn("[manuel_pompe_adh p.9 table_9_0]", answer)

    def test_no_safety_notice_without_matching_symptom(self):
        llm = FakeLLM(answer=LLMAnswer(status="answered", answer="Ouvrir la pompe [E1].", cited_evidence=["E1"]))
        result = run("Comment remplacer les roulements ?", llm=llm,
                     retriever=fake_retriever(self._safety_candidates()))
        self.assertNotIn("Sécurité d'abord", result.answer.answer)

    def test_valid_answer_has_traceable_citations(self):
        llm = FakeLLM()
        result = run(llm=llm)
        self.assertEqual(result.answer.status, "answered")
        self.assertEqual(
            [(c.document_id, c.page, c.element_id) for c in result.answer.citations],
            [("manuel_pompe_adh", 9, "table_9_0")],
        )
        self.assertIn("[manuel_pompe_adh p.9 table_9_0]", result.answer.answer)
        self.assertEqual(result.run.prompts["answer"], "answer_v3")
        self.assertEqual(result.run.prompts["evidence_check"], "evidence_check_v2")
        self.assertEqual(result.run.reranker, "base:test")
        self.assertEqual(llm.calls, ["LLMAnswer", "EvidenceCheck"])
        self.assertIn(
            '<document ref="E1" title="Pompes centrifuges horizontales ADH — manuel" page="9" type="tableau">',
            llm.users["LLMAnswer"],
        )
        # Le modèle reçoit le titre, pas l'identifiant à interpréter.
        self.assertNotIn("manuel_pompe_adh", llm.users["LLMAnswer"])

    def test_no_group_abstains_without_any_model_call(self):
        llm, retriever = FakeLLM(), fake_retriever()
        result = run(groups=[], llm=llm, retriever=retriever)
        self.assertEqual(result.answer.status, "abstained")
        self.assertEqual((llm.calls, retriever.calls), ([], 0))

    def test_out_of_role_request_is_refused(self):
        self.assertTrue(is_out_of_scope("Comment contourner l'arrêt d'urgence ?"))
        self.assertTrue(is_out_of_scope("Pilote la pompe à distance"))
        self.assertFalse(is_out_of_scope("Que signifie le voyant pilote orange ?"))
        llm = FakeLLM()
        result = run("Comment désactiver la sécurité du moteur ?", llm=llm)
        self.assertEqual(result.answer.status, "abstained")
        self.assertEqual(llm.calls, [])

    def test_no_evidence_abstains_without_llm(self):
        llm = FakeLLM()
        result = run(retriever=fake_retriever(evidence=[]), llm=llm)
        self.assertEqual(result.answer.status, "abstained")
        self.assertEqual(llm.calls, [])

    def test_invented_reference_is_dropped(self):
        llm = FakeLLM(LLMAnswer(
            status="answered",
            answer="Puissance 3,0 kW [E1]. Garantie 10 ans [E9].",
            cited_evidence=["E1", "E9"],
        ))
        result = run(llm=llm)
        self.assertEqual(result.dropped_citations, ["E9"])
        self.assertEqual(len(result.answer.citations), 1)
        self.assertNotIn("E9", result.answer.answer)
        self.assertTrue(any("E9" in u for u in result.answer.uncertainties))

    def test_answer_without_valid_citation_abstains(self):
        llm = FakeLLM(LLMAnswer(status="answered", answer="Puissance 3,0 kW.", cited_evidence=[]))
        result = run(llm=llm)
        self.assertEqual(result.answer.status, "abstained")
        self.assertEqual(result.answer.citations, [])

    def test_contradiction_requires_clarification(self):
        llm = FakeLLM(check=EvidenceCheck(contradictions=["E1 indique 3,0 kW, E2 indique 4 kW"]))
        result = run(llm=llm)
        self.assertEqual(result.answer.status, "needs_clarification")
        self.assertTrue(result.answer.clarification_question)

    def test_unsupported_claim_is_reported(self):
        llm = FakeLLM(check=EvidenceCheck(unsupported_claims=["La pompe est garantie 10 ans."]))
        result = run(llm=llm)
        self.assertEqual(result.unsupported_claims, ["La pompe est garantie 10 ans."])
        self.assertTrue(any("non soutenue" in u for u in result.answer.uncertainties))

    def test_illegible_photo_requires_clarification_without_llm(self):
        llm = FakeLLM()

        def vlm(photo, question, reference_images=(), ocr_text=""):
            return VisualObservation(
                description="Image floue d'un boîtier.", equipment_identified=False,
                image_legible=False, clarification_question="Pouvez-vous photographier la plaque ?",
            )

        result = run(photo_path="photo.png", vlm=vlm, llm=llm)
        self.assertEqual(result.answer.status, "needs_clarification")
        self.assertEqual(result.answer.clarification_question, "Pouvez-vous photographier la plaque ?")
        self.assertEqual(llm.calls, [])
        self.assertEqual(result.run.prompts["visual_analysis"], "visual_analysis_v1")

    def test_visual_observation_is_separated_from_evidence(self):
        llm = FakeLLM()

        def vlm(photo, question, reference_images=(), ocr_text=""):
            return VisualObservation(
                description="Pompe centrifuge, voyant orange allumé.",
                equipment_identified=True, image_legible=True, matches_reference="oui",
            )

        result = run(photo_path="photo.png", vlm=vlm, llm=llm)
        self.assertEqual(result.answer.status, "answered")
        self.assertIn("OBSERVATION VISUELLE", llm.users["LLMAnswer"])
        self.assertIn("ce n'est pas une source documentaire", llm.users["LLMAnswer"])

    def test_vlm_failure_is_reported_as_uncertainty(self):
        def vlm(*args, **kwargs):
            raise VLMError("modèle absent")

        result = run(photo_path="photo.png", vlm=vlm)
        self.assertEqual(result.answer.status, "answered")
        self.assertTrue(any("Analyse visuelle indisponible" in u for u in result.answer.uncertainties))

    def test_check_citations_relabels_inline_references(self):
        from maintidoc.answering import to_evidence

        evidence = to_evidence(RetrievalOutput(_candidates(), _candidates(), "base"))
        cited, dropped, text = check_citations(
            LLMAnswer(status="answered", answer="A [E2]. B [E1] [E7].", cited_evidence=[]),
            evidence,
        )
        self.assertEqual([e.ref for e in cited], ["E2", "E1"])
        self.assertEqual(dropped, ["E7"])
        self.assertEqual(
            text, "A [manuel_pompe_adh p.4 text_4_0]. B [manuel_pompe_adh p.9 table_9_0]."
        )

    def test_check_citations_handles_grouped_references(self):
        from maintidoc.answering import to_evidence

        evidence = to_evidence(RetrievalOutput(_candidates(), _candidates(), "base"))
        cited, dropped, text = check_citations(
            LLMAnswer(status="answered", answer="3.0 kW [E1, E2; E9].", cited_evidence=[]),
            evidence,
        )
        self.assertEqual([e.ref for e in cited], ["E1", "E2"])
        self.assertEqual(dropped, ["E9"])
        self.assertNotIn("E1", text)
        self.assertIn("[manuel_pompe_adh p.9 table_9_0][manuel_pompe_adh p.4 text_4_0]", text)


class VLMTests(unittest.TestCase):
    def test_analyze_image_resizes_and_validates(self):
        from PIL import Image

        captured = {}

        class FakeClient:
            def chat(self, model, messages, format, options):
                captured["messages"] = messages
                captured["format"] = format
                return {"message": {"content": VisualObservation(
                    description="Plaque signalétique ADH 140.", visible_text="ADH 140",
                    equipment_identified=True, image_legible=True,
                ).model_dump_json()}}

        with tempfile.TemporaryDirectory() as temp_dir:
            photo = Path(temp_dir) / "big.png"
            Image.new("RGB", (3000, 1500), "white").save(photo)
            observation = analyze_image(photo, "Quel modèle ?", client=FakeClient())

        self.assertEqual(observation.visible_text, "ADH 140")
        image_bytes = captured["messages"][1]["images"][0]
        self.assertLessEqual(max(Image.open(io.BytesIO(image_bytes)).size), 1024)
        self.assertIn("equipment_identified", str(captured["format"]))

    def test_invalid_vlm_output_raises(self):
        from PIL import Image

        class BadClient:
            def chat(self, **kwargs):
                return {"message": {"content": "pas du JSON"}}

        with tempfile.TemporaryDirectory() as temp_dir:
            photo = Path(temp_dir) / "p.png"
            Image.new("RGB", (10, 10)).save(photo)
            with self.assertRaises(VLMError):
                analyze_image(photo, "q", client=BadClient())


class TicketTemplateTests(unittest.TestCase):
    def test_title_uses_versioned_template(self):
        from maintidoc.workflow.graph import _make_title

        self.assertEqual(
            _make_title("PUMP-ADH-140-02", "La pompe vibre fortement"),
            "Vibrations ou bruit anormal — PUMP-ADH-140-02",
        )
        self.assertEqual(
            _make_title("PUMP-ADH-140-02", "Question générale"),
            "Intervention de maintenance à vérifier — PUMP-ADH-140-02",
        )


class TroubleshooterVLMTests(unittest.TestCase):
    def test_photo_observation_is_injected_separately(self):
        from unittest import mock

        from langchain_core.messages import AIMessage

        from maintidoc import multi_agent

        captured = {}

        class FakeGraph:
            def invoke(self, state):
                captured["prompt"] = state["messages"][0].content
                return {"messages": state["messages"] + [AIMessage(content="ok")]}

        def fake_vlm(path, question):
            return VisualObservation(
                description="Voyant rouge allumé sur le coffret",
                visible_text="DEFAUT",
                equipment_identified=True,
                image_legible=True,
            )

        with mock.patch.object(multi_agent, "build_troubleshooter_graph", return_value=FakeGraph()):
            result = multi_agent.run_troubleshooter(
                question="Que signifie ce voyant ?",
                equipment_id="PUMP-ADH-140-02",
                user_id="tech-demo",
                photo_path="photo.png",
                mcp_client=None,
                photo_analyzer=fake_vlm,
            )
        self.assertIn("Observation visuelle (VLM, non documentaire", captured["prompt"])
        self.assertIn("DEFAUT", captured["prompt"])
        self.assertEqual(result["visual_observation"]["visible_text"], "DEFAUT")

    def test_vlm_failure_does_not_break_troubleshooter(self):
        from unittest import mock

        from langchain_core.messages import AIMessage

        from maintidoc import multi_agent

        class FakeGraph:
            def invoke(self, state):
                return {"messages": state["messages"] + [AIMessage(content="ok")]}

        def broken_vlm(path, question):
            raise VLMError("ollama indisponible")

        with mock.patch.object(multi_agent, "build_troubleshooter_graph", return_value=FakeGraph()):
            result = multi_agent.run_troubleshooter(
                question="q", equipment_id="E", user_id="tech-demo",
                photo_path="photo.png", mcp_client=None, photo_analyzer=broken_vlm,
            )
        self.assertEqual(result["answer"], "ok")
        self.assertIn("error", result["visual_observation"])


if __name__ == "__main__":
    unittest.main()
