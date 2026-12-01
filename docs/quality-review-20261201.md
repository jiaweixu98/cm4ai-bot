# Ask TalentKG quality review — December 1, 2026

Review base: `origin/main` at `c23742d`. Changes are on `codex/quality-review-20261201`; no production deployment or merge into main was performed.

## Confirmed defects and changes

| Issue | User-visible effect | Implemented change |
| --- | --- | --- |
| [37](https://github.com/jiaweixu98/cm4ai-bot/issues/37) | Similar-work recommendations could use publications removed from chat context or excluded by affiliation/eligibility rules. | Carry selected IDs and affiliation into retrieval; apply source and target eligibility; preserve explicit empty selection. Unavailable evidence is not reported as an empty scientific result. |
| [38](https://github.com/jiaweixu98/cm4ai-bot/issues/38) | A candidate matching several focal papers could be ranked using the first, weaker pair. | Retain each candidate-paper pair's minimum distance before ranking and diversification. |
| [39](https://github.com/jiaweixu98/cm4ai-bot/issues/39) | An older selected paper disappeared from a subsequent evidence lookup if outside the first 24 profile papers. | Resolve explicit selected IDs directly after eligibility checks. |
| [40](https://github.com/jiaweixu98/cm4ai-bot/issues/40) | Opening examples invented the user's field or proposed study when interests were unset. | Retain six workflows; use opted-in interests, selected papers, or the linked profile. Empty-context examples ask for the user's own goal. Remove unused competing starter definitions. |
| [41](https://github.com/jiaweixu98/cm4ai-bot/issues/41) | Enter during Chinese/Japanese/Korean text composition could send an unfinished message. | Ignore composition-confirmation key events while retaining ordinary Enter and the send button. |
| [31](https://github.com/jiaweixu98/cm4ai-bot/issues/31) | A temporary Graph outage was cached as a missing author or no collaborators for 60 seconds. Caches had no size cap. | Separate outage from confirmed absence; return retryable 503; preserve exclusion safety. Bound each cache to 512 entries and 16 MiB of serialized data, with monotonic TTL, LRU eviction, locking and copies. Parallel misses may perform parallel reads; network calls do not hold a cache lock. |
| [42](https://github.com/jiaweixu98/cm4ai-bot/issues/42) | Installed Next and transitive packages had published advisories. | Pin Next 16.4.6 within the existing major version and update compatible transitive dependencies. The resulting npm audit reports zero advisories. This is dependency evidence, not a claim that every advisory was exploitable in this deployment. |

The similar-work regression suite was run against the old implementation and demonstrated wrong ranking, ignored scope, and incorrect outage/empty behavior before the patch. The composer regression was reproduced in the actual local browser: a composing Enter sent a request before the fix and preserves the draft afterward.

## Verification

- Backend: `python -m unittest discover -p 'test_*.py'`, with an explicit disposable `TEST_DATABASE_URL` on localhost:55432. Covers session ownership, optimistic revisions, 50 independent owners, hidden-chat late writes, publication corrections/eligibility, context restoration, agent recovery/cancellation, metadata outages/caching, and tool evidence contracts.
- Frontend: every `frontend/scripts/*-test.mjs` passes. These include saved people, standalone graph-session bootstrap, per-chat attachments/drafts, SSE cleanup, empty selection, starters and follow-ups.
- `frontend/scripts/review-chat-ui-smoke.cjs`: actual local Chrome against the production Next build; six workflows each for guest, Google-unlinked and ORCID-linked **fixture states** (18 opening flows), followed by continuation/history assertions. Also checks IME confirmation, a temporary chat failure and recovery, and a 390px viewport. HTTP model/account replies are fixtures; this does not verify external OAuth or model answer quality.
- `backend/research_contract_smoke.py`: offline research-answer grounding and tool contracts pass.
- `npm run build` passes with Next 16.4.6; `npm audit` reports zero advisories.
- A pre-existing macOS test failure compared a canonical `/private/var` path with a `/var` alias. The assertion now compares resolved paths; production path resolution is unchanged.

The local review venv contains only test dependencies. Running these checks does not load or mutate production users, conversations, or deployment state. The live-model scenario script remains opt-in; its inputs now provide explicit test goals after the neutral opening examples.

## Coverage and remaining work

This first pass reviewed the active Chat startup/handoff, composer, history persistence, context serialization, agent input/tool setup, evidence selection/rendering, similar-work retrieval and Graph metadata boundaries. It is not a claim that every line of the repository or every real model outcome has been reviewed.

- Catalog-only Graph authors are covered by issue #43 below. The remaining curated-to-indexed merge mapping limit is recorded explicitly.
- [30](https://github.com/jiaweixu98/cm4ai-bot/issues/30) remains: the shared inference queue and per-model timeout do not establish an end-to-end latency bound. It requires queue/cancellation and mixed-workload evaluation, not an arbitrary increase to the concurrency limit.
- External OAuth, live model recommendations and production capacity remain outside these isolated checks. The independent reviews are recorded below. No production-ready claim is made from fixture UI tests alone.
- The embedded Chat origin contract identified in the first review was resolved under [#49](https://github.com/jiaweixu98/cm4ai-bot/issues/49).

## Curated profile context (separate feature branch)

[43](https://github.com/jiaweixu98/cm4ai-bot/issues/43), branch `codex/catalog-author-context-20261201`: negative-ID Graph catalog authors now retain curated identity, reviewed affiliation, topics and publications. Context uses stable Graph publication-row references, refreshed at each context operation; removed papers disappear without broadening an explicit selection. Existing indexed-author publication policies still use the snapshot library. Coauthor and vector-only operations return `not_indexed` for curated profiles, and do not create false coauthor evidence or OpenAlex identifiers.

Verification: all **197** backend tests pass, including 12 added checks for old indexed, newly curated and unlinked user contexts, selection/history/empty scope, stale papers, Graph failure, and mocked actual agent setup. `python catalog_context_smoke.py http://127.0.0.1:4173 -1` passed against a real isolated Graph catalog response with two synthetic papers, exercising the actual detail/picker/resolve handlers, session normalization and mocked agent input. This is not a real OAuth or model-quality test. Independent review passed: the Graph UI reviewer ran 39 focused tests, then all 13 catalog tests after the alias correction, and found no further defect.

Independent catalog review identified an alias edge case: Graph can return a different negative canonical ID after merging curated profiles. The context overlay now respects that ID. Old paper-row references are discarded while retaining explicit selected scope; new references use the canonical author. A curated-to-indexed merge returns only a Graph 404 without the destination ID, so this branch safely drops stale curated references and requires reopening the newly linked profile; it cannot infer the missing mapping.
## Narrow-screen context button

[44](https://github.com/jiaweixu98/cm4ai-bot/issues/44), branch `codex/mobile-context-button-20261201`: limit icon-only mobile styling to the Back to graph action so the text-only Manage context action remains visible. `review-mobile-context-smoke.cjs` passed in actual Chrome at 320, 390 and 640px against the local Next development server, checking readable visible text, accessible name, width, drawer opening and Escape/aria-expanded. Production-build visual review follows with the complete feature stack.

## Explicit publication scope controls

[45](https://github.com/jiaweixu98/cm4ai-bot/issues/45), branch `codex/context-publication-scope-20261201`: expose All matching publications and Only the papers I choose as separate radio modes. The drawer explains the affiliation filter, eight-paper limit, and explicit zero selection. These controls apply to the user's profile publications, not to papers of added people or external literature. Request/history semantics are unchanged.

`review-context-scope-smoke.cjs` passed in actual Chrome at 390 and 1280px against local fixture APIs: initial all mode, explicit zero/selected request, cap at eight, removing all without broadening, explicit reset to all, and automatic selected mode after choosing one paper. `review-mobile-context-smoke.cjs` also passed at 320/390/640px. Independent visual review follows on the production build.

## Combined feature-stack verification

The common `codex/quality-review-20261201` branch includes the separately retained catalog, mobile-button and scope-control branches. All **198** backend tests pass against the disposable database, all **10** frontend `*-test.mjs` scripts pass, and the Next production build passes. Against the refreshed production-mode local frontend on port 3100, all three browser suites pass: 18 six-scenario opening flows across guest/Google-unlinked/ORCID-linked fixtures, mobile button checks at 320/390/640px, and scope-mode interactions at 390/1280px. Browser/model/account fixtures are not external OAuth or live model-quality validation.

## Readable starter descriptions

Independent visual review found [46](https://github.com/jiaweixu98/cm4ai-bot/issues/46): the six long prompt previews were clipped to two lines. Branch `codex/readable-starter-descriptions-20261201` gives each workflow a short, complete description and removes text clipping. Clicking still inserts the full personalized, editable prompt. Chrome checks at 390/1366px verify all six descriptions fit, with unset and long research interests, and that personalized content remains in the composer. This changes the card explanation, not the six workflows or prompt generation.

## Coauthor cache provider keys

[47](https://github.com/jiaweixu98/cm4ai-bot/issues/47), branch `codex/explore-cache-provider-keys-20261201`: identical unfiltered coauthor calls no longer retain fresh, unused affiliation callback identities in the cache key. Four request-local callbacks now share one computation/entry. Institution and geographic providers remain isolated for concurrent filtered requests, whose results still are not retained because live affiliations can change independently of publication revisions. Three added tests verify reuse and concurrent provider isolation. The complete backend suite is now **202 tests, all passing**.

The earlier catalog wrapper fix was independently verified with 54 catalog/discovery tests and a deliberately small byte ceiling: tracked cache bytes now match stored entry sizes and eviction stays within the bound. The original snapshot library remains the owner of indexed discovery's mutable caches.

## Independent graph cross-review

Against the modern-framework Graph preview on loopback port 4182 with a development Google identity from 4181, this reviewer independently verified the three map category controls, Google-only research-interest entry, and actual neighborhood discovery. Biomedical Text Mining and Ontologies returned 3,367 researchers across pages; a named result opened real profile/publication content, then closed back to the result list at 390px without overflow or runtime errors. Screenshots confirmed that unchecking dataset nodes removed the dataset markers. The separate default-visibility predicate regression passed for 2025/2026, older and undated researchers plus category/coauthor/neighborhood filters. This is local application behavior, not external OAuth or a production load result.

## Final independent checks and local service read test

The second independent reviewer passed all six workflows for both a Google development identity and an ORCID-linked curated-author fixture, on desktop and mobile. Model replies remained controlled fixtures, while catalog/publication selection and Graph-to-Chat navigation used the local services. They also verified the revised card descriptions at 1366/390px and explicit selected/empty/all context behavior.

Both final cache changes received independent review. For the unused-provider-key fix, four independent ResearchTools instances now share one 1,089-byte result and one computation; the reviewer reran three provider-key regressions plus 54 catalog/discovery tests. Institution/geography providers remain isolated when relevant.

After restarting only the isolated loopback backend with the offline model configuration, an 11-request read check passed, including 10 concurrent reads: health, indexed author summary/details, curated author details/publications, and four identical coauthor queries. The first coauthor read took 926 ms, repeated mixed reads 405–407 ms, and health 3.5 ms on this local machine. All repeated coauthor results were equal; indexed papers and both curated papers remained available. No model calls or data writes occurred. These timings are a local mixed-read smoke test, not a production capacity claim. No production deployment or main-branch merge was performed.


## Graph and Chat integration

The deployed graph points to a same-site `/matrix` URL. The revised Chat integration sends messages to the exact parent graph origin. Standalone Chat still reads its current account, and separate-origin installations can supply the graph origin when they build the frontend. Tests cover same-origin operation, a configured cross-origin graph and local development. All 11 frontend regression scripts and the Next production build pass with this change. [Feature branch](https://github.com/jiaweixu98/cm4ai-bot/tree/codex/graph-chat-message-origin-20261201)
