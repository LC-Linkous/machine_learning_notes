// Progress codes: a short text version of a student's shaky/okay/solid marks, to hand in
// or to move marks to another computer. Format:  ML1-<check>-<digits>
//   check:  4 hex digits from the list of topic ids, so a code made for a different topic list is refused
//   digits: one per topic, in topics.json order: 0 not marked, 1 shaky, 2 okay, 3 solid
// Decoding is strict: anything that doesn't match exactly is rejected, never partly applied.

const MARKS = [null, 'shaky', 'okay', 'solid'];
const CODE_RE = /^ML1-([0-9a-f]{4})-([0-3]{1,200})$/;

/** FNV-1a over the topic ids, folded to 16 bits. */
export function topicCheck(ids) {
  let h = 0x811c9dc5;
  for (const ch of ids.join('|')) {
    h ^= ch.codePointAt(0);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return ((h ^ (h >>> 16)) & 0xffff).toString(16).padStart(4, '0');
}

export function encodeProgress(ids, marks) {
  const digits = ids.map((id) => Math.max(0, MARKS.indexOf(marks[id] ?? null))).join('');
  return `ML1-${topicCheck(ids)}-${digits}`;
}

/** Returns { marks } or { error }. */
export function decodeProgress(ids, code) {
  if (typeof code !== 'string') return { error: 'That is not a progress code.' };
  const m = code.trim().replace(/\s+/g, '').match(CODE_RE);
  if (!m) return { error: 'That does not look like a progress code. Codes look like ML1-1a2b-0123….' };
  if (m[1] !== topicCheck(ids) || m[2].length !== ids.length) {
    return { error: 'This code was made for a different version of the topic list, so it cannot be loaded here.' };
  }
  const marks = {};
  ids.forEach((id, i) => { const v = MARKS[Number(m[2][i])]; if (v) marks[id] = v; });
  return { marks };
}
