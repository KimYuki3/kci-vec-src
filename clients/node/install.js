'use strict';
// npm runs this after installing: nothing to do when a ready-made binary for this machine came with the
// package (prebuilds/), otherwise build from the C sources (needs gcc / cc).
const fs = require('fs');
const path = require('path');
// the ready-made binary is loaded once here: where it does not load (an older or different C library,
// a CPU it was not built for) the C sources are built instead.
const pre = path.join(__dirname, 'prebuilds', `${process.platform}-${process.arch}`, 'kci_vec.node');
if (fs.existsSync(pre)) {
  try { require(pre); process.exit(0); } catch (e) {
    console.error('kci-vec: the ready-made binary does not load here (' + String(e && e.message).split('\n')[0] + '); building from the C sources');
  }
}
try {
  require('./build.js');
} catch (e) {
  console.error('\nkci-vec: could not build the native part: ' + (e && e.message ? e.message.split('\n')[0] : e));
  console.error('kci-vec: it needs a C compiler on the PATH (gcc; on Windows MinGW-w64, on macOS the command line tools).');
  console.error('kci-vec: after installing one, install again (in the source folder: "node build.js")\n');
  process.exit(1);
}
