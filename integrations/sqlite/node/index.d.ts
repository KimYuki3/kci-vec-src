/** The path of the extension for this system, as loadExtension() takes it. */
export function getLoadablePath(): string;
/** Load the extension into a database that has loadExtension() (better-sqlite3, node:sqlite, bun:sqlite). */
export function load(db: { loadExtension(path: string): unknown }, opts?: { vec0?: boolean }): void;
/** A list of numbers as the float32 blob the tables take. */
export function serializeFloat32(vector: ArrayLike<number>): Uint8Array;
