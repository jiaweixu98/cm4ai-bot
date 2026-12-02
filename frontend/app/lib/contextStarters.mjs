const WORKFLOW_DESCRIPTIONS = {
  'Find a mentor': 'Find researchers and papers to learn from.',
  'Build a team': 'Identify complementary expertise for your team.',
  'Find a niche': 'Explore research directions that connect your interests.',
  Explore: 'Find recorded coauthors and the papers they share.',
  Collaborate: 'Find Bridge2AI researchers with relevant expertise.',
  Promote: 'Find a research audience for a paper or abstract.',
};

// Editable researcher questions. Evidence and selection rules travel in context_choices,
// context_person_ids and the linked viewer ID, never as appended prompt instructions.
export function contextStarters({ choices = {}, people = [], personIds = [], linked = false, profileName = '' } = {}) {
  const personal = choices.personalContext || {};
  const interests = personal.useInterests !== false ? String(personal.interests || '').trim().slice(0, 600) : '';
  const topics = interests ? (personal.topics?.length ? personal.topics : interests.split(';'))
    .map(topic => String(topic).trim().slice(0, 200)).filter(Boolean) : [];
  const topic = index => topics[index % topics.length] || interests;
  const selectedPeople = people.filter(p => personIds.some(id => String(id) === String(p.authorId))).slice(0, 8);
  const papers = choices.publicationScope === 'selected' ? (choices.selectedPapers || []).filter(p => p.title).slice(0, 8) : [];
  const hasProfile = linked && choices.publicationScope !== 'selected';
  const researchBasis = papers.length ? 'my selected publications' : hasProfile ? 'my research profile' : '';
  const basis = interests ? 'Based on your interests' : papers.length ? 'With your selected papers'
    : hasProfile ? 'With your research profile' : 'Example question';
  const selectedName = selectedPeople.length === 1 ? String(selectedPeople[0].name || '').slice(0, 120) : '';
  const explore = linked ? 'Who are my top 10 recorded coauthors? Which publications do we share?'
    : selectedPeople.length
    ? `Show up to 10 recorded coauthors ${selectedName ? `of ${selectedName}` : 'of the researchers selected for this chat'}. Which publications do they share?`
    : "I'd like to explore a researcher's recorded coauthors. Can you help me choose a researcher?";
  const workflows = [
    ['Find a mentor', 'mentor', 'mentor', interests
      ? `I want to learn more about ${topic(0)}. Which researchers and papers could I learn from?`
      : researchBasis ? `Based on ${researchBasis}, which researchers and papers could help me develop my research skills?`
      : "I'd like to find a research mentor. Help me identify a direction that fits my interests and experience."],
    ['Build a team', 'collaborator', 'team', interests
      ? `I'm considering a study on ${topic(1)}. What complementary expertise would a team need, and who could contribute?`
      : researchBasis ? `What complementary expertise would a team need to build on ${researchBasis}, and who could contribute?`
      : "Help me build a research team. What do you need to know about my project and the expertise I already have?"],
    ['Find a niche', 'collaborator', 'sparkle', interests
      ? `What promising research directions could I explore in ${topic(2)}?`
      : researchBasis ? `What promising research directions could I explore based on ${researchBasis}?`
      : "Help me explore promising research directions. What should I tell you about my interests and methods?"],
    ['Explore', 'collaborator', 'sparkle', explore],
    ['Collaborate', 'collaborator', 'team', interests
      ? `I'm interested in ${topic(3)}. Which Bridge2AI researchers have relevant work I could build on?`
      : researchBasis ? `Which Bridge2AI researchers have work that complements ${researchBasis}?`
      : "I'd like to find a Bridge2AI collaborator. Help me clarify the research question and expertise I need."],
    ['Promote', 'collaborator', 'sparkle', papers.length
      ? "Who would be a relevant research audience for the first paper I've selected? Please suggest up to four researchers."
      : interests ? `I'm considering a paper on ${topic(4)}. Who would be a relevant research audience? Please suggest up to four researchers.`
      : "Help me find a relevant research audience for a paper. Which paper or abstract should I share?"],
  ];
  return workflows.map(([label,intent,icon,prompt]) => ({label,intent,icon,description:WORKFLOW_DESCRIPTIONS[label],basis:label === 'Explore'
    ? linked ? `For ${String(profileName || 'your linked profile').slice(0, 120)}` : selectedPeople.length ? 'With your selected researchers' : 'Choose a researcher'
    : label === 'Promote' && papers.length ? 'With your selected paper' : basis,prompt}));
}
