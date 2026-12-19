export type Id = number | bigint;
export type Vector = Float32Array | Float64Array | number[];
export type Ids = Id[] | BigUint64Array | Set<Id> | ArrayLike<number>;

export interface KciVecOptions {
  /** 'cosine' (default), 'l2' (squared Euclidean distance) or 'ip' (dot product) */
  metric?: 'cosine' | 'l2' | 'ip';
  M?: number;
  efc?: number;
  /** candidates scored on the floats; 0 keeps no floats (less memory, answers can miss rows). Default 200 */
  rerank?: number;
  /** l2 / ip: the longest vector to expect (0 = taken from the data at the build) */
  maxNorm?: number;
  /** keep identical vectors once */
  dedup?: boolean;
  /** answer ids as BigInt (needed for ids above 2^53 - 1) */
  bigint?: boolean;
}
export interface SearchOptions {
  ef?: number;
  rerankN?: number;
  /** only these ids may be answered */
  filter?: Ids;
  /** 'auto' (default): no row is missed while the floats are kept; 'graph': the graph search; 'exact' */
  method?: 'auto' | 'graph' | 'exact';
  threads?: number;
}
export interface Hit { id: Id; score: number; }
export interface WithinOptions {
  /** only these ids may be answered */
  filter?: Ids;
  /** at most this many (default: all) */
  limit?: number;
  /** with 'auto': how far below the nearest row the line may go (0.1) */
  band?: number;
  /** with 'auto': nothing below it, [] when even the nearest is below it */
  minScore?: number;
  threads?: number;
}
export interface KnnGraph { count: number; k: number; ids: BigUint64Array; neighbors: BigUint64Array; scores: Float32Array; }

export class KciVec {
  constructor(dim: number, opts?: KciVecOptions);
  readonly count: number;
  readonly dim: number;
  readonly metric: 'cosine' | 'l2' | 'ip';
  readonly isBuilt: boolean;
  readonly closed: boolean;
  add(id: Id, vec: Vector): void;
  addMany(ids: Ids, rows: Vector[] | Float32Array): number;
  /** graph: false = no graph, only what the exact answer needs: a much shorter build, the same answers from search() with nothing else given */
  build(opts?: { threads?: number; graph?: boolean }): number;
  buildAsync(opts?: { threads?: number; graph?: boolean }): Promise<number>;
  search(query: Vector, k?: number, opts?: SearchOptions): Hit[];
  searchAsync(query: Vector, k?: number, opts?: SearchOptions): Promise<Hit[]>;
  /** Every row at least as near as score (squared distance at most score for 'l2'), best first, none missed. 'auto' (cosine): the line where the scores drop the most. */
  searchWithin(query: Vector, score: number | 'auto', opts?: WithinOptions): Hit[];
  insert(id: Id, vec: Vector): void;
  delete(id: Id): boolean;
  /** Take ids out for good: in neither the memory nor a file saved afterwards. Returns how many were there. */
  forget(ids: Id | Ids): number;
  compact(): number;
  /** the smallest form, for searching only (one way); save() then writes the small index */
  shrink(opts?: { lowBits?: 2 | 4; threads?: number }): void;
  save(file: string, key?: string | Uint8Array | null): void;
  static load(file: string, key?: string | Uint8Array | null, opts?: { rerank?: number; bigint?: boolean }): KciVec;
  knnGraph(k?: number, opts?: { exact?: boolean; ef?: number; threads?: number }): KnnGraph;
  close(): void;
}

export type FieldValue = string | number | boolean | null | Array<string | number | boolean>;
export type Fields = Record<string, FieldValue>;
export type Condition = Record<string, unknown>;
export namespace where {
  /** the condition as a function of one record */
  function matcher(cond: Condition): (record: Fields | null | undefined) => boolean;
  /** the ids whose fields pass, for search(query, k, { filter }) */
  function ids<T extends Id>(fieldsById: Map<T, Fields> | Record<number, Fields>, cond: Condition): T[];
}

/** vectors of your own with string ids, a text and fields each; saved as a folder the Python client also opens */
export interface StoreRecord { id: string; vector: Vector; text?: string | null; fields?: Fields | null; }
export interface StoreHit { id: string; score: number; text: string; fields: Fields; }
export class Store {
  constructor(opts?: { metric?: 'cosine' | 'l2' | 'ip' });
  readonly size: number;
  readonly dim: number;
  readonly metric: 'cosine' | 'l2' | 'ip';
  ids(): string[];
  has(id: string): boolean;
  get(id: string): { text: string; fields: Fields } | null;
  /** an id that is already there is refused unless replace is true; a call that throws has added nothing */
  add(records: StoreRecord[], opts?: { replace?: boolean }): string[];
  delete(id: string): boolean;
  /** Take them out for good: nothing of them is in the folder the next save() writes. Without ids: what was deleted earlier. Returns how many were there. */
  forget(ids?: string | Iterable<string>): number;
  /** best first. cosine / ip: larger = nearer; l2: the squared distance, smaller = nearer */
  search(vector: Vector, k?: number, opts?: { where?: Condition; filter?: Iterable<string> }): StoreHit[];
  /** key: a passphrase; the index, the ids, the texts and the fields are then encrypted */
  save(dir: string, key?: string | Uint8Array | null): void;
  static load(dir: string, key?: string | Uint8Array | null): Store;
  close(): void;
}

/** texts in, a question in words in, the texts nearest in meaning out; saved as a folder the Python client also opens */
export type Embed = (texts: string[], isQuery: boolean) => Promise<Vector[]> | Vector[];
export interface TextHit { id: string; score: number; /** the part of the text that matched */ text: string; /** its [start, end] in characters */ span: [number, number]; fields: Fields; }
export class TextIndex {
  /**
   * Nothing given: a language model run by the package @huggingface/transformers (install it beside kci-vec).
   * embed: a function of your own instead. lang: 'ja' | 'en' (taken from the first texts when left out).
   * chunk: the length in characters of the parts a long text is cut into (0 = never cut).
   */
  constructor(opts?: { model?: string; embed?: Embed; lang?: 'ja' | 'en'; chunk?: number; overlap?: number });
  readonly size: number;
  readonly dim: number;
  readonly model: string;
  readonly lang: 'ja' | 'en' | null;
  readonly chunk: number | null;
  ids(): string[];
  has(id: string): boolean;
  get(id: string): { text: string; fields: Fields } | null;
  /** ids left out: '1', '2', ... An id that is already there is refused unless replace is true; a call that throws has added nothing */
  add(texts: string[] | string, opts?: { ids?: string[]; fields?: (Fields | null)[]; replace?: boolean }): Promise<string[]>;
  delete(id: string): boolean;
  /** Take them out for good: nothing of them is in the folder the next save() writes. Without ids: what was deleted earlier. Returns how many were there. */
  forget(ids?: string | Iterable<string>): number;
  /** best first (larger = nearer); a text is answered once, by its best part */
  search(query: string, k?: number, opts?: { where?: Condition; filter?: Iterable<string> }): Promise<TextHit[]>;
  /** Every text whose best part is at least as near as score (cosine), best first, each once, none missed. 'auto': the line where the scores drop the most. */
  searchWithin(query: string, score: number | 'auto', opts?: { where?: Condition; filter?: Iterable<string>; limit?: number; band?: number; minScore?: number }): Promise<TextHit[]>;
  /** The line for searchWithin() that best parts your examples: pairs [question, id] alike and unlike. */
  chooseLine(alike: Array<[string, string]>, unlike: Array<[string, string]>): Promise<{ line: number; right: number; total: number }>;
  /** key: a passphrase; the index, the ids, the texts and the fields are then encrypted */
  save(dir: string, key?: string | Uint8Array | null): void;
  /** an index made with a function of your own needs it again: { embed } */
  static load(dir: string, key?: string | Uint8Array | null, opts?: { embed?: Embed }): TextIndex;
  close(): void;
}
