import assert from "node:assert/strict";
import { citedPapers, makeReadingListRis } from "../app/lib/chatReadingList.mjs";

const publication = (title, fields = {}) => ({ title, source: "local_catalog", year: 2023, ...fields });
const reply = (...citations) => ({ role: "assistant", citations });
const work = publication("A voice benchmark", {url: "10.5555/Voice", evidence_id: "paper:first"});
const linked = publication(work.title, {url: "https://dx.doi.org/10.5555/voice", evidence_id: "paper:another"});
const voice = citedPapers([
  {role:"user", citations:[publication("My draft")]},
  reply(publication(work.title), work, linked),
  {role:"assistant", content:"Unstructured reference [1]"},
  reply(linked, {title:"Researcher's profile", source:"catalog_profile", url:work.url},
    {title:"Counts", source:"openalex_counts"}, {title:"Private upload", source:"attachment"}),
]);
assert.equal(voice.length, 1);
assert.equal(voice[0].replies, 2);
assert.equal(voice[0].year, "2023");
assert.equal(voice[0].doi, "10.5555/Voice");
assert.equal(voice[0].url, "https://doi.org/10.5555/Voice");
assert.equal(citedPapers([reply(work, publication(work.title, {url:"10.5555/other"}))]).length, 2);
assert.equal(citedPapers([reply({title:"Older record", url:"https://pubmed.ncbi.nlm.nih.gov/12345/"})]).length, 1);
assert.equal(citedPapers([reply({title:"Legacy author", url:"https://openalex.org/A123"})]).length, 0);
const common = {source:"catalog_library", evidence_id:"work:12345678901234567890",title:"Shared publication",year:2020};
const throughTwoPaths = citedPapers([reply({...common,url:"https://pubmed.ncbi.nlm.nih.gov/123/"}),
  reply({...common,source:"openalex",url:"https://openalex.org/W456"})]);
assert.deepEqual(throughTwoPaths.map(paper => paper.replies),[2]);
const [partial] = citedPapers([reply(publication("A title\nER  - forged", {year:"unknown", url:"javascript:void(0)"}))]);
assert.equal(partial.url, "");
assert.equal(partial.year, "");
assert.match(makeReadingListRis([partial]), /^TY  - GEN\r\nTI  - A title ER - forged\r\nER  - \r\n$/);
assert.match(makeReadingListRis(voice), /\r\nDO  - 10.5555\/Voice\r\n/);
assert.equal(makeReadingListRis(citedPapers([reply(null, {}, {source:"catalog_library",title:" "})])), "");
console.log("Reading-list evidence selection, per-reply counting, ambiguous titles, links and RIS passed.");

const french = "Les médicaments dans la vie de l'enfant";
const decomposed = french.normalize("NFD");
const alpha = "The effect of α on clinical response";
const beta = "The effect of β on clinical response";
const frenchWork = {url: "https://openalex.org/W2171970095"};
const equivalents = citedPapers([
  reply(publication(decomposed), publication(alpha)),
  reply(publication(french, frenchWork), publication(beta)),
  reply(publication(decomposed), publication(french)),
]);
assert.deepEqual(equivalents.map(({title, replies}) => [title, replies]), [
  [decomposed, 3], [alpha, 1], [beta, 1],
]);
assert.equal(equivalents[0].url, frenchWork.url);
const risTitles = makeReadingListRis(equivalents).split("\r\n")
  .filter(line => line.startsWith("TI  - ")).map(line => line.slice(6));
assert.deepEqual(risTitles, [decomposed, alpha, beta]);

const ambiguous = citedPapers([
  reply(publication(french, {url: "10.5555/first"}), publication(decomposed)),
  reply(publication(decomposed, {url: "10.5555/second"}), publication(french)),
]);
assert.deepEqual(ambiguous.map(({doi, replies}) => [doi, replies]), [
  ["10.5555/first", 1], ["", 2], ["10.5555/second", 1],
]);
console.log("PASS equivalent Unicode titles share one reference across replies and RIS while distinct or ambiguous papers keep their identities");
