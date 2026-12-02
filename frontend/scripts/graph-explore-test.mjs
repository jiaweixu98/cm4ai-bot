import assert from "node:assert/strict";
import { graphExploreFilters } from "../app/lib/graphExplore.mjs";

const search={author_id:"42",coauthors_only:true,specialty:"retina",work_ids:null,publication_affiliation:"all"};
const selection=(...ids)=>({publicationScope:"selected", selectedPapers:ids.map(work_id=>({author_id:"42",work_id}))});
assert.equal(graphExploreFilters(null,null,"42"),null);
for(const invalid of [{coauthors_only:false},{author_id:"unlinked"},{work_ids:"W1"},{from_year:2025,to_year:2010}]) {
  assert.equal(graphExploreFilters({...search,...invalid},null,"42"),null);
}
assert.equal(graphExploreFilters(search,null,"42").work_ids,null);
assert.deepEqual(graphExploreFilters(search,selection(),"42").work_ids,[]);
assert.deepEqual(graphExploreFilters({...search,work_ids:[]},selection("W1"),"42").work_ids,[]);
assert.deepEqual(graphExploreFilters({...search,work_ids:["W1","W3"]},selection("W1","W2"),"42").work_ids,["W1"]);
assert.equal(graphExploreFilters(search,selection(),"99").work_ids,null);
const ids=Array.from({length:120},(_,i)=>`W${i}`);
assert.deepEqual(graphExploreFilters({...search,work_ids:ids},selection(...ids),"42").work_ids,ids);
const choices={publicationFilters:[{author_id:"42",affiliation:"lab-b"}]};
assert.equal(graphExploreFilters(search,choices,"42").publication_affiliation,"lab-b");
assert.equal(graphExploreFilters({...search,publication_affiliation:"lab-a"},choices,"42"),null);
console.log("PASS coauthor Graph filters, invalid searches, explicit empty selections, other authors and affiliation restrictions");

const fullCatalog = {...search, publication_basis:"author_catalog", from_year:2020};
const restored = graphExploreFilters(fullCatalog);
const map = graphExploreFilters(restored, {...selection("W1"), ...choices}, "42");
assert.equal(map.publication_basis, "author_catalog");
assert.equal(map.from_year, 2020);
assert.equal(map.work_ids, null);
assert.equal(map.publication_affiliation, "all");
assert.deepEqual(graphExploreFilters({...search,publication_basis:"chat_background"},selection("W1"),"42").work_ids,["W1"]);
assert.equal(graphExploreFilters({...search,publication_basis:"invalid"},null,"42"),null);
