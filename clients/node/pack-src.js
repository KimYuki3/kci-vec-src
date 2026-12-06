'use strict';
// Copies the C sources the build needs into ./src, so that the package stands alone (npm pack runs this).
const fs = require('fs');
const path = require('path');
const root = path.join(__dirname, '..', '..');
const dst = path.join(__dirname, 'src');
fs.mkdirSync(dst, { recursive: true });
for (const f of ['kci_vec.c', 'kci_vec.h', 'kci_crypt.h', 'kci_win_compat.h', 'kci_sparse.c', 'kci_sparse.h']) fs.copyFileSync(path.join(root, f), path.join(dst, f));
fs.copyFileSync(path.join(root, 'LICENSE'), path.join(__dirname, 'LICENSE'));
// the page for AI coding assistants (one copy, kept with the Python client)
fs.copyFileSync(path.join(root, 'clients', 'python', 'kci_vec', 'AI_GUIDE.md'), path.join(__dirname, 'AI_GUIDE.md'));
console.log('copied the sources to ' + dst);
