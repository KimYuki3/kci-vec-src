'use strict';
// Builds build/kci_vec.node with gcc / cc: kci_vec_node.c + kci_vec.c + kci_sparse.c (for the files Store keeps
// beside the index), nothing else linked.
// Needs the node-api-headers package (npm install) for node_api.h and, on Windows, the list of Node's exports.
// The tools run in this folder and get every path relative to it (the name of the folder above does not matter then).
// CC = the compiler (default gcc, cc on macOS); KCI_VEC_MARCH = the -march value (default x86-64-v3 on x86-64).
const { execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const hdr = require('node-api-headers');

const here = __dirname;
const src = [path.join(here, '..', '..'), path.join(here, 'src')].find((d) => fs.existsSync(path.join(d, 'kci_vec.c')));   // the repository's own first, then the copy a package carries
if (!src) throw new Error('kci_vec.c was not found (looked in ./src and ../..)');
const out = path.join(here, 'build');
fs.mkdirSync(out, { recursive: true });
const cc = process.env.CC || (process.platform === 'darwin' ? 'cc' : 'gcc');
const rel = (p) => path.relative(here, p) || '.';
const run = (cmd, args) => { console.log(cmd + ' ' + args.join(' ')); execFileSync(cmd, args, { stdio: 'inherit', cwd: here }); };

const flags = ['-O3', '-std=gnu11', '-fno-strict-aliasing', '-I' + rel(hdr.include_dir), '-I' + rel(src), '-shared'];
if (process.arch === 'x64') flags.push('-march=' + (process.env.KCI_VEC_MARCH || 'x86-64-v3'), '-maes', '-mprefer-vector-width=256');
else if (process.env.KCI_VEC_MARCH) flags.push('-march=' + process.env.KCI_VEC_MARCH);
const files = ['kci_vec_node.c', rel(path.join(src, 'kci_vec.c')), rel(path.join(src, 'kci_sparse.c'))];
const target = path.join(out, 'kci_vec.node');
if (process.platform === 'win32') {
  // MinGW: the import library for Node's own exports is made from the list node-api-headers carries
  const imp = rel(path.join(out, 'libnode_api.a'));
  run('dlltool', ['-d', rel(hdr.def_paths.node_api_def), '-l', imp]);
  run(cc, [...flags, '-fno-ipa-bit-cp', '-static', '-static-libgcc', '-s', '-o', rel(target), ...files, imp]);
} else if (process.platform === 'darwin') {
  run(cc, [...flags, '-fPIC', '-undefined', 'dynamic_lookup', '-o', rel(target), ...files, '-lpthread', '-lm']);
} else {
  run(cc, [...flags, '-fPIC', '-o', rel(target), ...files, '-lpthread', '-lm']);
}
console.log('built ' + target);
