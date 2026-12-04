'use strict';
// Conditions on the fields you keep beside your vectors: the same rules as kci_vec.where of the Python
// client. matcher(cond)(record) -> true / false; ids(fieldsById, cond) -> the ids that pass, for search({ filter }).
//   { genre: 'scifi' }                         the field has that value
//   { year: { $gte: 2000, $lt: 2010 } }        comparisons: $eq $ne $gt $gte $lt $lte $in $nin $contains $exists
//   { $or: [ {...}, {...} ] }, $and, $not      combine conditions
// A field that holds an array matches when one of its items does. A record without the field matches only $ne, $nin
// and { $exists: false }. Values of another kind never match (1 is not '1', true is not 1).
const OPS = ['$eq', '$ne', '$gt', '$gte', '$lt', '$lte', '$in', '$nin', '$contains', '$exists'];
const kind = (x) => (typeof x === 'boolean' ? 'b' : typeof x === 'number' && !Number.isNaN(x) ? 'n' : typeof x === 'bigint' ? 'n' : typeof x === 'string' ? 's' : null);
const items = (x) => (Array.isArray(x) ? x : [x]);
const same = (x, v) => items(x).some((y) => kind(y) === kind(v) && y == v);      // == : 5 and 5n are the same number
const has = (m, f) => m != null && Object.prototype.hasOwnProperty.call(m, f) && m[f] != null;
const show = (x) => { try { return JSON.stringify(x, (k, v) => (typeof v === 'bigint' ? String(v) : v)); } catch (e) { return String(x); } };
const plain = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);

function one(field, op, v) {
  if (!OPS.includes(op)) throw new RangeError(`where: ${show(op)} is not known (field ${show(field)}); the comparisons are ${OPS.join(', ')}`);
  if (op === '$eq' || op === '$ne') {
    if (kind(v) === null) throw new TypeError(`where: ${show(field)} ${op} needs a string, a number or true / false, not ${show(v)}`);
    return op === '$eq' ? (m) => has(m, field) && same(m[field], v) : (m) => !(has(m, field) && same(m[field], v));
  }
  if (op === '$gt' || op === '$gte' || op === '$lt' || op === '$lte') {
    if (kind(v) !== 'n' && kind(v) !== 's') throw new TypeError(`where: ${show(field)} ${op} needs a number or a string, not ${show(v)}`);
    const cmp = { $gt: (a, b) => a > b, $gte: (a, b) => a >= b, $lt: (a, b) => a < b, $lte: (a, b) => a <= b }[op];
    return (m) => has(m, field) && items(m[field]).some((y) => kind(y) === kind(v) && cmp(y, v));
  }
  if (op === '$in' || op === '$nin') {
    const vs = v instanceof Set ? Array.from(v) : v;
    if (!Array.isArray(vs) || vs.some((y) => kind(y) === null)) throw new TypeError(`where: ${show(field)} ${op} needs an array of strings, numbers or true / false, not ${show(v)}`);
    const hit = (m) => has(m, field) && vs.some((y) => same(m[field], y));
    return op === '$in' ? hit : (m) => !hit(m);
  }
  if (op === '$contains') {
    if (kind(v) === null) throw new TypeError(`where: ${show(field)} $contains needs a string, a number or true / false, not ${show(v)}`);
    return (m) => has(m, field) && (typeof m[field] === 'string' ? typeof v === 'string' && m[field].includes(v) : Array.isArray(m[field]) && same(m[field], v));
  }
  if (typeof v !== 'boolean') throw new TypeError(`where: ${show(field)} $exists needs true or false, not ${show(v)}`);
  return (m) => has(m, field) === v;
}

function compile(cond, names) {
  if (!plain(cond) || Object.keys(cond).length === 0) throw new TypeError(`where: a condition must be an object such as { genre: 'scifi' }, not ${show(cond)}`);
  const parts = [];
  for (const [key, v] of Object.entries(cond)) {
    if (key === '$and' || key === '$or') {
      if (!Array.isArray(v) || v.length === 0) throw new TypeError(`where: ${key} needs an array of conditions, not ${show(v)}`);
      const subs = v.map((c) => compile(c, names));
      parts.push(key === '$and' ? (m) => subs.every((s) => s(m)) : (m) => subs.some((s) => s(m)));
    } else if (key === '$not') {
      const sub = compile(v, names); parts.push((m) => !sub(m));
    } else if (key.startsWith('$')) {
      throw new RangeError(OPS.includes(key) ? `where: ${show(key)} cannot stand here; a comparison goes inside a field: { year: { ${key}: ... } }`
                                             : `where: ${show(key)} is not known ($and, $or, $not combine conditions)`);
    } else if (plain(v)) {
      if (Object.keys(v).length === 0) throw new TypeError(`where: field ${show(key)} has an empty comparison`);
      for (const [op, x] of Object.entries(v)) { parts.push(one(key, op, x)); if (op !== '$exists') names.add(key); }
    } else {
      if (v == null) throw new TypeError(`where: to ask for records without ${show(key)} write { ${key}: { $exists: false } }`);
      parts.push(one(key, '$eq', v)); names.add(key);
    }
  }
  return parts.length === 1 ? parts[0] : (m) => parts.every((p) => p(m));
}

/** The condition as a function: matcher(cond)(record) -> true / false. */
function matcher(cond) { return compile(cond, new Set()); }

/**
 * The ids whose fields pass the condition, for search(query, k, { filter }). fieldsById: a Map (id -> fields) or a
 * plain object (its keys are then taken as numbers). A field name that no record has throws: a mistyped name would
 * otherwise answer nothing, silently.
 */
function ids(fieldsById, cond) {
  const names = new Set(), ok = compile(cond, names);
  const isMap = fieldsById instanceof Map;
  if (!isMap && !plain(fieldsById)) throw new TypeError('where: the fields must be a Map (id -> fields) or an object');
  const entries = isMap ? Array.from(fieldsById.entries()) : Object.entries(fieldsById).map(([k, v]) => {
    const n = Number(k);
    if (!Number.isSafeInteger(n) || n < 0 || String(n) !== k) throw new TypeError(`where: the key ${show(k)} is not an id (a whole number); use a Map for BigInt ids`);
    return [n, v];
  });
  const known = new Set();
  for (const [, rec] of entries) if (rec != null) for (const f of Object.keys(rec)) known.add(f);
  const bad = Array.from(names).filter((n) => !known.has(n)).sort();
  if (bad.length) {
    const some = Array.from(known).sort();
    throw new RangeError(`where: no record has the field ${show(bad[0])}` + (some.length ? `; the fields are ${some.slice(0, 20).map(show).join(', ')}${some.length > 20 ? ' ...' : ''}` : '; no record has any field'));
  }
  return entries.filter(([, rec]) => ok(rec)).map(([id]) => id);
}

module.exports = { matcher, ids };
