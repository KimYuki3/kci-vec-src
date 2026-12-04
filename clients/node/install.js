'use strict';
// npm runs this after installing: nothing to do when a ready-made binary for this machine came with the
// package (prebuilds/), otherwise build from the C sources (needs gcc / cc).
const fs = require('fs');
const path = require('path');
if (fs.existsSync(path.join(__dirname, 'prebuilds', `${process.platform}-${process.arch}`, 'kci_vec.node'))) process.exit(0);
try {
  require('./build.js');
} catch (e) {
  console.error('\nkci-vec: could not build the native part: ' + (e && e.message ? e.message.split('\n')[0] : e));
  console.error('kci-vec: it needs a C compiler on the PATH (gcc; on Windows MinGW-w64, on macOS the command line tools).');
  console.error('kci-vec: after installing one, run "node build.js" in ' + __dirname + '\n');
  process.exit(1);
}
