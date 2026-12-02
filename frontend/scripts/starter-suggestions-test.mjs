import assert from "node:assert/strict";
import {starterInput, fetchStarterSuggestions, starterKeys} from "../app/lib/starterSuggestions.mjs";

const options = {aid:"10",linked:true,people:[{authorId:1,name:"Chosen"}, {authorId:2,name:"Other"}],
  personIds:[1],choices:{personalContext:{topics:["Eyes","Glucose"],useInterests:true},publicationScope:"selected",
    selectedPapers:[{author_id:10,title:"Selected"},{author_id:11,title:"Other"}]}};
const input = starterInput(options);
assert.deepEqual(input.context,{interests:["Eyes","Glucose"],people:["Chosen"],linked:true,publication_scope:"selected",paper_titles:["Selected"],selected_paper_count:1});
assert.equal(input.sample,null);
const empty = starterInput({...options,choices:{...options.choices,personalContext:{...options.choices.personalContext,useInterests:false},selectedPapers:[]}});
assert.deepEqual(empty.context.interests,[]);
assert.deepEqual(empty.context.paper_titles,[]);
assert.equal(empty.sample,null);
const eligible=starterInput({...options,choices:{publicationScope:"eligible", publicationFilters:[{author_id:10,affiliation:"reviewed group"}]}});
assert.deepEqual(eligible.sample,{author:"10",affiliation:"reviewed group"});
assert.equal(starterInput({...options,linked:false}).sample,null);
assert.deepEqual(starterInput({...options,linked:false}).context.paper_titles,[]);

const calls=[];
const workflows=Object.fromEntries(starterKeys.map(k=>[k,{description:"Description "+k,question:"Question "+k}]));
global.fetch=async (url,opts)=>{
  calls.push({url,opts});
  if(url.includes("publications"))return Response.json({papers:[{title:"Eligible"},{title:"Eligible"}]});
  return Response.json({workflows});
};
const signal=new AbortController().signal;
assert.deepEqual(await fetchStarterSuggestions(eligible,"token",signal),workflows);
assert.match(calls[0].url,/affiliation=reviewed\+group/);
assert.deepEqual(JSON.parse(calls[1].opts.body).paper_titles,["Eligible"]);
assert.equal(calls[1].opts.headers["x-matrix-user-token"],"token");
calls.length=0;
await fetchStarterSuggestions(empty,"token",signal);
assert.equal(calls.length,1);
assert.deepEqual(JSON.parse(calls[0].opts.body).paper_titles,[]);
global.fetch=async()=>Response.json({workflows:{}});
await assert.rejects(fetchStarterSuggestions(empty,"token",signal),/Incomplete/);
console.log("PASS starter context honors opt-out, own selected papers, explicit empty scope, scoped eligible titles, people selection, and incomplete results");

const large = starterInput({...options,choices:{publicationScope:"selected", selectedPapers:Array.from({length:311},(_,i)=>({author_id:10,title:"Study "+i}))}});
assert.equal(large.context.selected_paper_count,311);
assert.equal(large.context.paper_titles.length,8);
assert.ok(large.context.paper_titles.includes("Study 310"));
