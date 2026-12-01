"""Lightweight contract checks for MATRIX research tools and answer publication."""

from research_agent import INSTRUCTIONS, AnswerBlock, AnswerPart, ResearchAnswer, ShortlistEntry, render_answer
from research_tools import ResearchTools


PEOPLE = {
    "1": {"name": "Alex One", "affiliation": "North", "papers": [{"title": "Alpha methods for health data"}]},
    "2": {"name": "Blair Two", "affiliation": "Central", "papers": [{"title": "Alpha and beta clinical systems"}]},
    "3": {"name": "Casey Three", "affiliation": "South", "papers": [{"title": "Beta methods in hospitals"}]},
    "4": {"name": "Dana Four", "affiliation": "East", "papers": [{"title": "Alpha methods for health data"}]},
}


def details(author_id):
    return PEOPLE.get(str(author_id))


def search(query, _scope, _excluded):
    if query == "alpha":
        return [{"author_id": "1"}, {"author_id": "2"}]
    if query == "beta":
        return [{"author_id": "2"}, {"author_id": "3"}]
    return []


def answer_for(tools, *, uncited=False):
    by_author = {record["author_id"]: evidence_id for evidence_id, record in tools.evidence.items()
                 if record["source"] == "local_catalog"}
    # Deliberately reverse model order. Publication must retain service order.
    entries = [
        ShortlistEntry(author_id=author_id, why=f"{PEOPLE[author_id]['name']} covers the requested topic.",
                       evidence_ids=[] if uncited else [by_author[author_id]])
        for author_id in ("3", "1", "2")
    ]
    return ResearchAnswer(
        blocks=[AnswerBlock(kind="general", person_ids=[],
                            parts=[AnswerPart(text="These results cover both requirements.", evidence_ids=[])])],
        shortlist=entries,
        shortlist_kind="researchers",
        shortlist_title="alpha and beta",
        result_update="keep",
        task_goal="Find researchers spanning alpha and beta",
        task_requirements=["alpha", "beta"],
        suggested_followups=[],
    )


def main():
    tools = ResearchTools(lambda *_: [], details, search)
    result = tools.search_people("Find researchers spanning alpha and beta", ["alpha", "beta"], "all", [])
    assert [person["author_id"] for person in result["people"]] == ["2", "1", "3"]
    assert result["ranking"] == "rrf-v1"
    assert result["people"][0]["facet_ranks"] == {"alpha": 2, "beta": 1}

    rendered = render_answer(answer_for(tools), tools)
    assert [person["author_id"] for person in rendered["shortlist"]] == ["2", "1", "3"]
    assert rendered["result_update"] == "replace"
    assert rendered["working_context"]["requirements"] == ["alpha", "beta"]

    uncited = render_answer(answer_for(tools, uncited=True), tools)
    assert "shortlist" not in uncited, "uncited cards must not be published"

    unsupported = ResearchAnswer(
        blocks=[
            AnswerBlock(kind="research", person_ids=["2"],
                        parts=[AnswerPart(text="Blair Two proved a clinical outcome.", evidence_ids=[])]),
            AnswerBlock(kind="general", person_ids=[],
                        parts=[AnswerPart(text="I need stronger evidence for the outcome claim.", evidence_ids=[])]),
        ],
        shortlist=[], shortlist_kind="researchers", shortlist_title="",
        result_update="keep", task_goal="Assess Blair Two", task_requirements=[], suggested_followups=[],
    )
    narrowed = render_answer(unsupported, tools)
    assert "proved a clinical outcome" not in narrowed["reply"]
    assert "stronger evidence" in narrowed["reply"]

    identity = ResearchAnswer(
        blocks=[AnswerBlock(kind="research", person_ids=["2"], parts=[
            AnswerPart(text="Blair Two is at Central.", evidence_ids=["profile:2"])])],
        shortlist=[], shortlist_kind="researchers", shortlist_title="", result_update="replace",
        task_goal="", task_requirements=[], suggested_followups=["Compare Blair Two and Alex One"])
    fresh = ResearchTools(lambda *_: [], details, search)
    fresh.read_person_evidence("2", "")
    shown = render_answer(identity, fresh)
    assert "at Central" in shown["reply"] and shown["result_update"] == "keep"
    assert shown["suggested_followups"] == ["Compare Blair Two and Alex One"]
    team_tools = ResearchTools(lambda *_: [], details, search)
    team = team_tools.assemble_team("alpha-beta project", ["alpha", "beta"], "all", [])
    assert [m["author_id"] for m in team["members_in_role_order"]] == ["1", "2"]
    assert team["members_in_role_order"][1]["team_role"] == "beta"
    team_answer = answer_for(team_tools)
    team_answer.shortlist = [e for e in team_answer.shortlist if e.author_id in {"1", "2"}]
    team_cards = render_answer(team_answer, team_tools)["shortlist"]
    assert [(c["author_id"], c["role"]) for c in team_cards] == [("1", "alpha"), ("2", "beta")]
    # Reproduce the live failure: refine a team, then issue a generic search for
    # more evidence. The final cards must still be the assembled, role-ordered team.
    team_tools.assemble_team("refined project", ["beta", "alpha"], "all", [])
    preserved = team_tools.search_people("more evidence", ["alpha"], "all", [])
    assert preserved["status"] == "team_preserved"
    preserved_cards = render_answer(answer_for(team_tools), team_tools)["shortlist"]
    assert [(c["author_id"], c["role"]) for c in preserved_cards] == [("2", "beta"), ("1", "alpha")]
    team_tools.read_person_evidence("2", "beta")
    assert [p["author_id"] for p in team_tools.result_people] == ["2", "1"]
    # New user turns get a fresh tool context, so changing the task still replaces results.
    next_turn = ResearchTools(lambda *_: [], details, search)
    changed = next_turn.search_people("just alpha researchers", ["alpha"], "all", [])
    assert changed["status"] == "ok"
    assert [p["author_id"] for p in next_turn.result_people] == ["1", "2"]

    own = ResearchTools(lambda *_: [], details, search, self_id="2")
    assert "2" not in [p["author_id"] for p in own.search_people("q", ["alpha", "beta"], "all", [])["people"]]
    own.read_person_evidence("2", "")
    own.read_person_evidence("1", "")
    paper = {r["author_id"]: e for e, r in own.evidence.items() if r["source"] == "local_catalog"}
    yours = ResearchAnswer(
        blocks=[AnswerBlock(kind="general", person_ids=[], parts=[
            AnswerPart(text="Your clinical systems work is a base.", evidence_ids=[paper["2"]]),
            AnswerPart(text="Alex One studies alpha.", evidence_ids=[paper["1"]])])],
        shortlist=[], shortlist_kind="researchers", shortlist_title="", result_update="keep",
        task_goal="", task_requirements=[], suggested_followups=[])
    reply = render_answer(yours, own)["reply"]
    assert "Your clinical systems" in reply and "Alex One studies" not in reply
    titled = yours.model_copy(deep=True)
    titled.blocks = [AnswerBlock(kind="research", person_ids=["1"], parts=[
        AnswerPart(text="**Alpha methods niche**", evidence_ids=[]),
        AnswerPart(text="- Alex One studies alpha.", evidence_ids=[paper["1"]]),
        AnswerPart(text="Alex One proved alpha works.", evidence_ids=[])])]
    reply = render_answer(titled, own)["reply"]
    assert "**Alpha methods niche**" in reply and "proved" not in reply
    titled.blocks.append(AnswerBlock(kind="research", person_ids=["1"], parts=[
        AnswerPart(text="**Lonely niche**", evidence_ids=[]),
        AnswerPart(text="Alex One proved beta works.", evidence_ids=[])]))
    assert "Lonely niche" not in render_answer(titled, own)["reply"]

    shared = ResearchTools(lambda *_: [], details, search)
    shared.read_person_evidence("1", "")
    shared.read_person_evidence("4", "")
    ids = [e for e, r in shared.evidence.items() if r["source"] == "local_catalog"]
    both = ResearchAnswer(
        blocks=[AnswerBlock(kind="research", person_ids=["1", "4"], parts=[
            AnswerPart(text="Alex One and Dana Four coauthored alpha methods.", evidence_ids=ids)])],
        shortlist=[], shortlist_kind="researchers", shortlist_title="", result_update="keep",
        task_goal="", task_requirements=[], suggested_followups=[])
    shown = render_answer(both, shared)
    assert len(shown["citations"]) == 1 and shown["reply"].count("[1]") == 1, shown["reply"]

    niche = ResearchTools(lambda *_: [], details, search)
    niche.openalex_requests = 99
    near = niche.analyze_niche(["alpha"], None)
    assert near["status"] == "partial" and near["catalog_researchers_near_niche"]
    pick = near["catalog_researchers_near_niche"][0]
    niche_answer = ResearchAnswer(
        blocks=[AnswerBlock(kind="general", person_ids=[], parts=[
            AnswerPart(text="**Alpha niche**", evidence_ids=[]),
            AnswerPart(text="- Why it fits you: it extends your methods work.", evidence_ids=[])])],
        shortlist=[ShortlistEntry(author_id=pick["author_id"], why="Near the alpha niche.",
                                  evidence_ids=[pick["papers"][0]["evidence_id"]])],
        shortlist_kind="researchers", shortlist_title="People near these niches", result_update="keep",
        task_goal="", task_requirements=[], suggested_followups=[])
    shown = render_answer(niche_answer, niche)
    assert shown["shortlist"][0]["role"] == "alpha" and shown["result_update"] == "replace"
    assert "Why it fits you" in shown["reply"] and "[" not in shown["reply"]
    niche_answer.blocks = [AnswerBlock(kind="general", person_ids=[], parts=[
        AnswerPart(text="**Alpha niche** Why it fits: it extends your methods work.", evidence_ids=[]),
        AnswerPart(text="Recent work: none listed.", evidence_ids=[])])]
    reply = render_answer(niche_answer, niche)["reply"]
    assert reply == "**Alpha niche**\n- Why it fits: it extends your methods work.\n- Recent work: none listed.", reply

    mine = ResearchTools(lambda *_: [], details, search, self_id="2")
    mine.read_person_evidence("2", "")
    own_paper = next(e for e, r in mine.evidence.items() if r["source"] == "local_catalog")
    about_me = ResearchAnswer(
        blocks=[AnswerBlock(kind="general", person_ids=[], parts=[
            AnswerPart(text="Your clinical systems work is a base.", evidence_ids=[own_paper])])],
        shortlist=[], shortlist_kind="researchers", shortlist_title="", result_update="keep",
        task_goal="", task_requirements=[], suggested_followups=[])
    shown = render_answer(about_me, mine)
    assert shown["reply"] == "Your clinical systems work is a base." and not shown["citations"], shown

    import research_skills
    assert set(research_skills.SKILLS) >= {"find_mentor", "build_team", "find_niche"}
    assert "find_similar_work" in INSTRUCTIONS

    def similar(_author_id, *, work_ids=None, affiliation='all'):
        return [
            {"author_id": "1", "their_title": "Alpha methods for health data", "their_year": 2024,
             "your_title": "Alpha and beta clinical systems", "your_year": 2023,
             "their_work_id": "W123456789", "your_work_id": "W987654321"},
            {"author_id": "3", "their_title": "Beta methods in hospitals", "their_year": 2022,
             "your_title": "Alpha and beta clinical systems", "your_year": 2023,
             "their_work_id": "", "your_work_id": ""},
        ]

    class Library:
        def work(self, work_id):
            if work_id == "W123456789":
                return {"title": "Alpha methods for health data", "year": 2024, "work_id": work_id,
                        "abstract": "Methods for clinical alpha signals.", "doi": "", "pmid": "",
                        "venue": "", "cited_by": 1}
            return None

    near = ResearchTools(lambda *_: [], details, search, similar=similar, library=Library(), self_id="2")
    found = near.find_similar_work("")
    assert [person["author_id"] for person in found["people"]] == ["1", "3"], found
    assert found["people"][0]["your_title"] == "Alpha and beta clinical systems"
    assert found["people"][0]["papers"][0]["title"] == "Alpha methods for health data"
    assert "clinical alpha" in found["people"][0]["papers"][0]["abstract"]
    evidence_id = found["people"][0]["matched_paper_evidence_id"]
    assert near.evidence[evidence_id]["source"] == "local_catalog"
    assert near.result_query == "similar to your recent work"
    paired = ResearchAnswer(
        blocks=[AnswerBlock(kind="general", person_ids=[], parts=[
            AnswerPart(text="These people have not written with you.", evidence_ids=[])])],
        shortlist=[
            ShortlistEntry(author_id="3", why="Casey Three studies beta methods in hospitals.",
                           evidence_ids=[found["people"][1]["matched_paper_evidence_id"]]),
            ShortlistEntry(author_id="1", why="Alex One studies alpha methods for health data.",
                           evidence_ids=[evidence_id]),
        ],
        shortlist_kind="researchers", shortlist_title="", result_update="keep",
        task_goal="", task_requirements=[], suggested_followups=[],
    )
    shown = render_answer(paired, near)
    assert [card["author_id"] for card in shown["shortlist"]] == ["1", "3"]
    assert shown["shortlist"][0]["papers"][0]["title"] == "Alpha methods for health data"
    assert shown["result_update"] == "replace"
    assert shown["shortlist_title"] == "similar to your recent work"
    guest = ResearchTools(lambda *_: [], details, search, similar=similar)
    assert guest.find_similar_work("")["reason"] == "no_focal_person"
    missing = ResearchTools(lambda *_: [], details, search, self_id="2")
    assert missing.find_similar_work("")["status"] == "empty" and "reason" not in missing.find_similar_work("2")
    traced = ResearchTools(lambda *_: [], details, search, self_id="2")
    outcome = traced.search_people("alpha", [], "all", [])
    traced.record_decision(traced.search_people, ("alpha", ["beta"], "all", []), outcome)
    traced.record_decision(traced.find_paper_audience, ("", "T", "x" * 900), None, error="ValueError")
    first, second = traced.trace
    assert first["name"] == "search_people" and first["args"]["question"] == "alpha"
    assert first["result_count"] == len(outcome["people"]) and first["method"] == outcome["ranking"]
    assert second["args"]["abstract"] == {"chars": 900} and second["method"] == "error:ValueError"
    print("research contract smoke: ok")


if __name__ == "__main__":
    main()
